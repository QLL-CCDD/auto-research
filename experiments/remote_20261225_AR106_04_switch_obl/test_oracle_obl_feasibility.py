import time, sys, json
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
config = dict(DEFAULT_OV2_CONFIG)  # LR=2.5e-4, NUM_ENVS=512, NUM_STEPS=128, NUM_MINIBATCHES=8, TOTAL=30M
num_envs = int(config["NUM_ENVS"])
num_steps = int(config["NUM_STEPS"])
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

def run_oracle_ev_obl(seed: int, force_btn_prob: float = 0.0):
    """
    Exact zero-variance analytical Oracle-Recipe OBL with full GAE(0.95) over all 131,072 samples/update.
    When an agent has NOT seen R or lit L since last recipe sample, its transition reward is replaced by
    exact 0.5*(r(recipe=0) + r(recipe=1))!
    Optionally (force_btn_prob > 0): tests if preventing early button-L extinction breaks cold-start deadlock.
    """
    net = ActorCriticRNN(action_dim=env.num_actions, gru_hidden_dim=gru_dim, fc_dim_size=fc_dim)
    lr_sched = make_lr_schedule(config, num_updates, 8 * 4)
    tx = optax.chain(optax.clip_by_global_norm(0.25), optax.adam(lr_sched, eps=1e-5))
    rew_sh = optax.linear_schedule(1.0, 0.0, int(config["REW_SHAPING_HORIZON"]))

    @jax.jit
    def _run(rng):
        rng, kn, ke = jax.random.split(rng, 3)
        params = net.init(kn, ScannedRNN.initialize_carry(num_envs, gru_dim), (jnp.zeros((1, num_envs, *obs_shape), jnp.float32), jnp.zeros((1, num_envs), jnp.bool_)))
        ts = TrainState.create(apply_fn=net.apply, params=params, tx=tx)
        obsv, st = jax.vmap(env.reset)(jax.random.split(ke, num_envs))
        hst = ScannedRNN.initialize_carry(num_actors, gru_dim)
        ld = jnp.zeros((num_actors,), jnp.bool_)
        seen = jax.vmap(_agent_sees_recipe)(st)  # (E, 2)

        def _upd(carry, u_idx):
            ts_c, st_c, lob, ldn, h_c, seen_c, key = carry
            ih = h_c
            af = rew_sh(u_idx * num_steps * num_envs)

            def _step(rs, _):
                st_s, lo, ld_s, hs, sn, k = rs
                k, ka, ks, ks_alt, kr = jax.random.split(k, 5)
                ob = jnp.concatenate([lo["agent_0"], lo["agent_1"]], axis=0).astype(jnp.float32)
                hn, pi, val, _ = net.apply(ts_c.params, hs, (ob[None, ...], ld_s[None, ...]))
                act = pi.sample(seed=ka)[0]
                lp = pi.log_prob(act[None, ...])[0]
                a0, a1 = act[:num_envs], act[num_envs:]

                # Real transition
                nob, nst, rew, dn, info = jax.vmap(env.step)(jax.random.split(ks, num_envs), st_s, {"agent_0": a0, "agent_1": a1})
                # Alt-recipe transition (exact 2nd branch of 1-bit recipe expectation!)
                alt_rec = jnp.where(st_s.recipe == r0_enc, r1_enc, r0_enc)
                _, _, rew_alt, _, info_alt = jax.vmap(env.step)(jax.random.split(ks_alt, num_envs), st_s.replace(recipe=alt_rec), {"agent_0": a0, "agent_1": a1})

                r0_true = rew["agent_0"].astype(jnp.float32) + af * info["shaped_reward"]["agent_0"].astype(jnp.float32)
                r1_true = rew["agent_1"].astype(jnp.float32) + af * info["shaped_reward"]["agent_1"].astype(jnp.float32)
                r0_alt = rew_alt["agent_0"].astype(jnp.float32) + af * info_alt["shaped_reward"]["agent_0"].astype(jnp.float32)
                r1_alt = rew_alt["agent_1"].astype(jnp.float32) + af * info_alt["shaped_reward"]["agent_1"].astype(jnp.float32)

                # Exact zero-variance OBL reward: true reward if agent has seen recipe, else 0.5*(r_true + r_alt)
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

                # Auto-reset done envs
                ro, rs_ = jax.vmap(env.reset)(jax.random.split(kr, num_envs))
                nob_f = jax.tree.map(lambda a, b: jnp.where(da[:, None, None, None], a, b), ro, nob)
                nst_f = jax.tree.map(lambda a, b: jnp.where(da.reshape((-1,) + (1,) * (a.ndim - 1)), a, b), rs_, nst)
                sn_res = jax.vmap(_agent_sees_recipe)(rs_)
                sn_f = jnp.where(da[:, None], sn_res, sn_n)

                return (nst_f, nob_f, db, hn, sn_f, k), (ob, ld_s, act, lp, val[0], rb, db, rew["agent_0"].astype(jnp.float32), btn_on, cor)

            (st_c, lob, ldn, h_c, seen_c, key), traj = jax.lax.scan(_step, (st_c, lob, ldn, h_c, seen_c, key), None, length=num_steps)
            obs_t, ld_t, act_t, lp_t, val_t, rew_t, db_t, rraw_t, btn_t, cor_t = traj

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

            def _ep(es, _):
                ts_e, ke = es
                ke, kp = jax.random.split(ke)
                perm = jax.random.permutation(kp, num_actors)
                shuf = jax.tree.map(lambda x: jnp.take(x, perm, axis=1), (ih[None,...], obs_t, ld_t, act_t, lp_t, val_t, adv, tgt))
                mbs = jax.tree.map(lambda x: jnp.swapaxes(x.reshape([x.shape[0], 8, -1] + list(x.shape[2:])), 1, 0), shuf)
                def _mb(tm, mb):
                    ihm, om, dm, am, lpm, vm, gaem, tgtm = mb
                    def _loss(p):
                        _, pi, val, _ = net.apply(p, ihm[0], (om, dm))
                        lp = pi.log_prob(am)
                        vc = vm + jnp.clip(val - vm, -0.2, 0.2)
                        vl = 0.5 * jnp.maximum(jnp.square(val - tgtm), jnp.square(vc - tgtm)).mean()
                        ratio = jnp.exp(lp - lpm)
                        gn = (gaem - gaem.mean()) / (gaem.std() + 1e-8)
                        la = -jnp.minimum(ratio * gn, jnp.clip(ratio, 0.8, 1.2) * gn).mean()
                        ent = pi.entropy().mean()
                        return la + 0.5 * vl - 0.01 * ent, ent
                    (_, ent_v), g = jax.value_and_grad(_loss, has_aux=True)(tm.params)
                    return tm.apply_gradients(grads=g), ent_v
                ts_e, ents = jax.lax.scan(_mb, ts_e, mbs)
                return (ts_e, ke), jnp.mean(ents)
            (ts_c, key), ep_ents = jax.lax.scan(_ep, (ts_c, key), None, length=4)

            def _cb(u, rr, btnf, corf, hv):
                if int(u) % 50 == 0 or int(u) == num_updates - 1:
                    print(f"  [OracleEV-OBL upd {int(u):3d}/{num_updates}] raw_ret={float(rr):+6.1f} | btn_step={float(btnf)*100:4.2f}% | cor_deliv/ep={float(corf):4.2f} | H={float(hv):.3f}", flush=True)
            jax.debug.callback(_cb, u_idx, jnp.mean(rraw_t)*400.0, jnp.mean(btn_t), jnp.mean(cor_t)*400.0, jnp.mean(ep_ents))
            return (ts_c, st_c, lob, ldn, h_c, seen_c, key), None

        fin, _ = jax.lax.scan(_upd, (ts, st, obsv, ld, hst, seen, rng), jnp.arange(num_updates))
        return fin[0].params

    t0 = time.time()
    p = _run(jax.random.PRNGKey(seed))
    jax.block_until_ready(p)
    print(f"Finished OracleEV-OBL seed={seed} in {time.time()-t0:.1f}s", flush=True)
    def _apply(pr, h, x):
        hn, pi, _, _ = net.apply(pr, h, x)
        return hn, pi
    ev = evaluate_seed_population(env, _apply, {seed: p}, num_episodes=500, greedy=False)
    print(f"  [EVAL OracleEV-OBL] SP={ev['sp_mean']:+6.2f} | btn_L/deliv={ev['sp_button_l_before_delivery']*100:5.1f}% | btn_L/ep={ev['sp_button_l_per_ep']:.2f} | MI={ev['sp_cheap_talk_mi_bits']:.3f}", flush=True)

run_oracle_ev_obl(101)
