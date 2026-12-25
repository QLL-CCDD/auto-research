import time, sys
import jax
jax.config.update("jax_default_matmul_precision", "highest")
jax.config.update("jax_enable_x64", False)
import jax.numpy as jnp
import numpy as np
import optax
from flax.training.train_state import TrainState
sys.path.insert(0, "/root/qll/ar-exp/AR106-04/exp")
from overcooked_v2_common import DEFAULT_OV2_CONFIG, make_ov2_env, ActorCriticRNN, ScannedRNN, make_lr_schedule, evaluate_seed_population
from jaxmarl.environments.overcooked_v2.common import DynamicObject, StaticObject

layout = "grounded_coord_simple"
env = make_ov2_env(layout)
config = dict(DEFAULT_OV2_CONFIG)
num_envs = 512
num_steps = 128
num_actors = 2 * num_envs
num_updates = int(config["TOTAL_TIMESTEPS"]) // num_steps // num_envs
gru_dim, fc_dim = 128, 128
obs_shape = env.obs_shape
r0_enc = DynamicObject.get_recipe_encoding(env.possible_recipes[0])
r1_enc = DynamicObject.get_recipe_encoding(env.possible_recipes[1])
view_sz = int(env.agent_view_size)
H, W = env.height, env.width
yy, xx = jnp.meshgrid(jnp.arange(H), jnp.arange(W), indexing="ij")

def _agent_sees_recipe(state):
    st_l = state.grid[:, :, 0]
    ex_l = state.grid[:, :, 2]
    vis = (st_l == StaticObject.RECIPE_INDICATOR) | ((st_l == StaticObject.BUTTON_RECIPE_INDICATOR) & (ex_l > 0))
    def _one(ax, ay):
        return jnp.any(vis & (jnp.abs(xx - ax) <= view_sz) & (jnp.abs(yy - ay) <= view_sz))
    return jax.vmap(_one)(state.agents.pos.x, state.agents.pos.y)

def run_oracle_ev_plus_stream_a(seed: int):
    """
    Symmetric 50% Stream-A (Ego=pi_l, Partner=Uniform pi_0, 50/50 seat alternation)
    + 50% (pi_l, pi_l) with Exact Zero-Variance Oracle-EV OBL reward and full 128-step GAE(0.95).
    Also tests whether maintaining moderate early entropy (0.025 -> 0.005) prevents premature button-L extinction.
    """
    net = ActorCriticRNN(action_dim=env.num_actions, gru_hidden_dim=gru_dim, fc_dim_size=fc_dim)
    lr_sched = make_lr_schedule(config, num_updates, 8 * 4)
    tx = optax.chain(optax.clip_by_global_norm(0.25), optax.adam(lr_sched, eps=1e-5))
    rew_sh = optax.linear_schedule(1.0, 0.0, int(config["REW_SHAPING_HORIZON"]))
    ent_sched = optax.linear_schedule(0.025, 0.005, num_updates)

    # Env partition (512 envs):
    #   0..127:   Stream A (agent_0 = Uniform pi_0, agent_1 = pi_l) -> update ONLY agent_1!
    #   128..255: Stream A (agent_0 = pi_l, agent_1 = Uniform pi_0) -> update ONLY agent_0!
    #   256..511: (pi_l, pi_l) with Exact Oracle-EV OBL reward      -> update BOTH!
    e_idx = jnp.arange(num_envs)
    a0_is_unif = (e_idx < 128)
    a1_is_unif = (e_idx >= 128) & (e_idx < 256)
    tmask_a0 = (~a0_is_unif).astype(jnp.float32)
    tmask_a1 = (~a1_is_unif).astype(jnp.float32)
    tmask_all = jnp.concatenate([tmask_a0, tmask_a1], axis=0)  # (1024,)

    @jax.jit
    def _run(rng):
        rng, kn, ke = jax.random.split(rng, 3)
        params = net.init(kn, ScannedRNN.initialize_carry(num_envs, gru_dim), (jnp.zeros((1, num_envs, *obs_shape), jnp.float32), jnp.zeros((1, num_envs), jnp.bool_)))
        ts = TrainState.create(apply_fn=net.apply, params=params, tx=tx)
        obsv, st = jax.vmap(env.reset)(jax.random.split(ke, num_envs))
        hst = ScannedRNN.initialize_carry(num_actors, gru_dim)
        ld = jnp.zeros((num_actors,), jnp.bool_)
        seen = jax.vmap(_agent_sees_recipe)(st)

        def _upd(carry, u_idx):
            ts_c, st_c, lob, ldn, h_c, seen_c, key = carry
            ih = h_c
            af = rew_sh(u_idx * num_steps * num_envs)
            ec = ent_sched(u_idx)

            def _step(rs, _):
                st_s, lo, ld_s, hs, sn, k = rs
                k, ka, ku0, ku1, ks, ks_alt, kr = jax.random.split(k, 7)
                ob = jnp.concatenate([lo["agent_0"], lo["agent_1"]], axis=0).astype(jnp.float32)
                hn, pi, val, _ = net.apply(ts_c.params, hs, (ob[None, ...], ld_s[None, ...]))
                act = pi.sample(seed=ka)[0]
                lp = pi.log_prob(act[None, ...])[0]
                a0_pi, a1_pi = act[:num_envs], act[num_envs:]
                a0_u = jax.random.randint(ku0, (num_envs,), 0, env.num_actions)
                a1_u = jax.random.randint(ku1, (num_envs,), 0, env.num_actions)
                a0 = jnp.where(a0_is_unif, a0_u, a0_pi)
                a1 = jnp.where(a1_is_unif, a1_u, a1_pi)

                nob, nst, rew, dn, info = jax.vmap(env.step)(jax.random.split(ks, num_envs), st_s, {"agent_0": a0, "agent_1": a1})
                alt_rec = jnp.where(st_s.recipe == r0_enc, r1_enc, r0_enc)
                _, _, rew_alt, _, info_alt = jax.vmap(env.step)(jax.random.split(ks_alt, num_envs), st_s.replace(recipe=alt_rec), {"agent_0": a0, "agent_1": a1})

                r0_true = rew["agent_0"].astype(jnp.float32) + af * info["shaped_reward"]["agent_0"].astype(jnp.float32)
                r1_true = rew["agent_1"].astype(jnp.float32) + af * info["shaped_reward"]["agent_1"].astype(jnp.float32)
                r0_alt = rew_alt["agent_0"].astype(jnp.float32) + af * info_alt["shaped_reward"]["agent_0"].astype(jnp.float32)
                r1_alt = rew_alt["agent_1"].astype(jnp.float32) + af * info_alt["shaped_reward"]["agent_1"].astype(jnp.float32)

                r0_obl = jnp.where(sn[:, 0], r0_true, 0.5 * (r0_true + r0_alt))
                r1_obl = jnp.where(sn[:, 1], r1_true, 0.5 * (r1_true + r1_alt))
                rb = jnp.concatenate([r0_obl, r1_obl], axis=0)

                da = dn["__all__"].astype(jnp.bool_)
                db = jnp.concatenate([da, da], axis=0)
                st_l = nst.grid[:, :, :, 0]
                ex_l = nst.grid[:, :, :, 2]
                btn_on = jnp.any((st_l == StaticObject.BUTTON_RECIPE_INDICATOR) & (ex_l > 0), axis=(1, 2)).astype(jnp.float32)
                cor = nst.new_correct_delivery.astype(jnp.float32)

                new_sn = jax.vmap(_agent_sees_recipe)(nst)
                reset_sn = nst.new_correct_delivery.astype(jnp.bool_) | da
                sn_n = jnp.where(reset_sn[:, None], new_sn, sn | new_sn)

                ro, rs_ = jax.vmap(env.reset)(jax.random.split(kr, num_envs))
                nob_f = jax.tree.map(lambda a, b: jnp.where(da[:, None, None, None], a, b), ro, nob)
                nst_f = jax.tree.map(lambda a, b: jnp.where(da.reshape((-1,) + (1,) * (a.ndim - 1)), a, b), rs_, nst)
                sn_res = jax.vmap(_agent_sees_recipe)(rs_)
                sn_f = jnp.where(da[:, None], sn_res, sn_n)

                # Track SP-half (envs 256..511) AND StreamA-cook-half (envs 0..127) separately!
                return (nst_f, nob_f, db, hn, sn_f, k), (
                    ob, ld_s, act, lp, val[0], rb, db,
                    rew["agent_0"][256:].astype(jnp.float32), btn_on[256:], cor[256:],
                    rew["agent_0"][:128].astype(jnp.float32), cor[:128],
                )

            (st_c, lob, ldn, h_c, seen_c, key), traj = jax.lax.scan(_step, (st_c, lob, ldn, h_c, seen_c, key), None, length=num_steps)
            obs_t, ld_t, act_t, lp_t, val_t, rew_t, db_t, rraw_sp, btn_sp, cor_sp, rraw_sa, cor_sa = traj

            lob_b = jnp.concatenate([lob["agent_0"], lob["agent_1"]], axis=0).astype(jnp.float32)
            _, _, lv, _ = net.apply(ts_c.params, h_c, (lob_b[None, ...], ldn[None, ...]))
            lv = lv[0]

            def _gae(carry, x):
                g, nv = carry
                r, v, d = x
                nd = 1.0 - d.astype(jnp.float32)
                dl = r + 0.99 * nv * nd - v
                g = dl + 0.99 * 0.95 * nd * g
                return (g, v), g
            _, adv = jax.lax.scan(_gae, (jnp.zeros_like(lv), lv), (rew_t, val_t, db_t), reverse=True, unroll=16)
            tgt = adv + val_t
            m_seq = jnp.broadcast_to(tmask_all[None, :], adv.shape)

            def _ep(es, _):
                ts_e, ke = es
                ke, kp = jax.random.split(ke)
                perm = jax.random.permutation(kp, num_actors)
                shuf = jax.tree.map(lambda x: jnp.take(x, perm, axis=1), (ih[None,...], obs_t, ld_t, act_t, lp_t, val_t, adv, tgt, m_seq))
                mbs = jax.tree.map(lambda x: jnp.swapaxes(x.reshape([x.shape[0], 8, -1] + list(x.shape[2:])), 1, 0), shuf)
                def _mb(tm, mb):
                    ihm, om, dm, am, lpm, vm, gaem, tgtm, mm = mb
                    msum = jnp.maximum(jnp.sum(mm), 1.0)
                    def _loss(p):
                        _, pi, val, _ = net.apply(p, ihm[0], (om, dm))
                        lp = pi.log_prob(am)
                        vc = vm + jnp.clip(val - vm, -0.2, 0.2)
                        vl = 0.5 * jnp.sum(jnp.maximum(jnp.square(val - tgtm), jnp.square(vc - tgtm)) * mm) / msum
                        ratio = jnp.exp(lp - lpm)
                        gm = jnp.sum(gaem * mm) / msum
                        gv = jnp.sum(jnp.square(gaem - gm) * mm) / msum
                        gn = (gaem - gm) / jnp.sqrt(gv + 1e-8)
                        la = -jnp.sum(jnp.minimum(ratio * gn, jnp.clip(ratio, 0.8, 1.2) * gn) * mm) / msum
                        ent = jnp.sum(pi.entropy() * mm) / msum
                        return la + 0.5 * vl - ec * ent, ent
                    (_, ent_v), g = jax.value_and_grad(_loss, has_aux=True)(tm.params)
                    return tm.apply_gradients(grads=g), ent_v
                ts_e, ents = jax.lax.scan(_mb, ts_e, mbs)
                return (ts_e, ke), jnp.mean(ents)
            (ts_c, key), ep_ents = jax.lax.scan(_ep, (ts_c, key), None, length=4)

            def _cb(u, rsp, bsp, csp, rsa, csa, hv):
                if int(u) % 50 == 0 or int(u) == num_updates - 1:
                    print(
                        f"  [OracleEV+StreamA upd {int(u):3d}/{num_updates}] SP_raw={float(rsp):+6.1f} | SP_btn={float(bsp)*100:5.2f}% "
                        f"| SP_cor={float(csp):4.2f} || SA_cook_raw={float(rsa):+6.1f} | SA_cor={float(csa):4.2f} | H={float(hv):.3f}",
                        flush=True,
                    )
            jax.debug.callback(
                _cb, u_idx,
                jnp.mean(rraw_sp)*400.0, jnp.mean(btn_sp), jnp.mean(cor_sp)*400.0,
                jnp.mean(rraw_sa)*400.0, jnp.mean(cor_sa)*400.0, jnp.mean(ep_ents),
            )
            return (ts_c, st_c, lob, ldn, h_c, seen_c, key), None

        fin, _ = jax.lax.scan(_upd, (ts, st, obsv, ld, hst, seen, rng), jnp.arange(num_updates))
        return fin[0].params

    t0 = time.time()
    p = _run(jax.random.PRNGKey(seed))
    jax.block_until_ready(p)
    print(f"Finished OracleEV+StreamA seed={seed} in {time.time()-t0:.1f}s", flush=True)
    def _apply(pr, h, x):
        hn, pi, _, _ = net.apply(pr, h, x)
        return hn, pi
    ev = evaluate_seed_population(env, _apply, {seed: p}, num_episodes=500, greedy=False)
    evg = evaluate_seed_population(env, _apply, {seed: p}, num_episodes=500, greedy=True)
    print(f"  [EVAL stoch ] SP={ev[sp_mean]:+6.2f} | btn_L/deliv={ev[sp_button_l_before_delivery]*100:5.1f}% | btn_L/ep={ev[sp_button_l_per_ep]:.2f} | MI={ev[sp_cheap_talk_mi_bits]:.3f}", flush=True)
    print(f"  [EVAL greedy] SP={evg[sp_mean]:+6.2f} | btn_L/deliv={evg[sp_button_l_before_delivery]*100:5.1f}% | btn_L/ep={evg[sp_button_l_per_ep]:.2f} | MI={evg[sp_cheap_talk_mi_bits]:.3f}", flush=True)

run_oracle_ev_plus_stream_a(101)
