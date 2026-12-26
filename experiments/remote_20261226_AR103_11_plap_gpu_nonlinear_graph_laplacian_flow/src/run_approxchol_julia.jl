#!/usr/bin/env julia
# External Strong Baseline (A3.3): Pre-warmed Julia Laplacians.jl ApproxChol (Kyng-Sachdeva / Livne arXiv:2607.03503)
# Solves exact Graph p-Laplacian min_{x|_L=g} (1/p) sum w_e |x_u - x_v|^p using identical
# p-continuation chord-Newton + Eisenstat-Walker forcing + Armijo line search, with Iron Law #1
# mandatory JIT compilation & solver warmup before timing!

using SparseArrays
using LinearAlgebra
using JSON
using Laplacians

function neumaier_sum(arr::AbstractVector{Float64})
    s = 0.0
    c = 0.0
    @inbounds for x in arr
        t = s + x
        if abs(s) >= abs(x)
            c += (s - t) + x
        else
            c += (x - t) + s
        end
        s = t
    end
    return s + c
end

function build_free_adj_and_pin(n::Int, u::Vector{Int}, v::Vector{Int}, cond::Vector{Float64}, is_free::Vector{Int})
    free_idx = findall(==(1), is_free)
    nf = length(free_idx)
    remap = fill(0, n)
    @inbounds for (k, i) in enumerate(free_idx)
        remap[i] = k
    end

    # Build symmetric adjacency A_ff for free-free edges and pin diagonal d_pin for free-pinned edges
    m = length(u)
    I_ff = Int[]
    J_ff = Int[]
    V_ff = Float64[]
    sizehint!(I_ff, 2 * m)
    sizehint!(J_ff, 2 * m)
    sizehint!(V_ff, 2 * m)
    d_pin = zeros(Float64, nf)

    @inbounds for e in 1:m
        ru = remap[u[e]]
        rv = remap[v[e]]
        ce = cond[e]
        if ru > 0 && rv > 0
            push!(I_ff, ru); push!(J_ff, rv); push!(V_ff, ce)
            push!(I_ff, rv); push!(J_ff, ru); push!(V_ff, ce)
        elseif ru > 0
            d_pin[ru] += ce
        elseif rv > 0
            d_pin[rv] += ce
        end
    end
    A_ff = sparse(I_ff, J_ff, V_ff, nf, nf)
    return A_ff, d_pin, free_idx
end

function eval_energy_grad(n::Int, u::Vector{Int}, v::Vector{Int}, w::Vector{Float64},
                          is_free::Vector{Int}, x::Vector{Float64}, p::Float64, eps_reg::Float64)
    m = length(u)
    grad = zeros(Float64, n)
    cond = Vector{Float64}(undef, m)
    e_terms = Vector{Float64}(undef, m)
    inv_p = 1.0 / p
    pm2 = p - 2.0
    pm1 = p - 1.0
    @inbounds for e in 1:m
        ui = u[e]; vi = v[e]; we = w[e]
        d = x[ui] - x[vi]
        ad = abs(d)
        ad_pm2 = (pm2 == 0.0) ? 1.0 : (ad ^ pm2)
        e_terms[e] = inv_p * we * ad_pm2 * d * d
        flux = we * ad_pm2 * d
        grad[ui] += flux
        grad[vi] -= flux
        cond[e] = pm1 * we * (ad_pm2 + eps_reg)
    end
    @inbounds for i in 1:n
        if is_free[i] == 0
            grad[i] = 0.0
        end
    end
    E = neumaier_sum(e_terms)
    gnorm = norm(grad)
    return E, gnorm, grad, cond
end

function solve_plap_approxchol(n::Int, u::Vector{Int}, v::Vector{Int}, w::Vector{Float64},
                               is_free::Vector{Int}, g_vals::Vector{Float64},
                               p_target::Float64, max_wall_s::Float64)
    # Integer continuation schedule matching pLap-GPU
    p_schedule = Float64[2.0]
    cur = 2.0
    while cur < p_target - 1e-9
        nxt_raw = min(p_target, cur * 1.75)
        nxt = (p_target / nxt_raw < 1.25) ? p_target : Float64(max(round(Int, nxt_raw), round(Int, cur) + 1))
        nxt = min(nxt, p_target)
        if nxt > p_schedule[end] + 1e-9
            push!(p_schedule, nxt)
        end
        cur = nxt
    end

    # Iron Law #1: mandatory JIT + ApproxChol warmup on this graph before timing!
    A0, dpin0, fidx0 = build_free_adj_and_pin(n, u, v, w, is_free)
    f_warm = approxchol_sddm(lap(A0) + spdiagm(0 => dpin0); tol=1e-4, maxits=50, verbose=false)
    _ = f_warm(ones(Float64, length(fidx0)))

    t0 = time_ns()
    x = copy(g_vals)
    total_nt = 0
    total_setup_s = 0.0
    total_solve_s = 0.0
    timed_out = false

    for (s_idx, p_cur) in enumerate(p_schedule)
        timed_out && break
        is_final = (s_idx == length(p_schedule))
        stage_gtol = is_final ? 1e-10 : 1e-3
        stage_max_nt = (p_cur == 2.0) ? 1 : (is_final ? 50 : 12)
        g0 = 0.0
        prev_gnorm = 0.0

        for nt in 1:stage_max_nt
            if (time_ns() - t0) * 1e-9 > max_wall_s
                timed_out = true
                break
            end
            eps_reg = 0.0
            if p_cur > 2.0
                max_d = 0.0
                @inbounds for e in 1:length(u)
                    ad = abs(x[u[e]] - x[v[e]])
                    if ad > max_d; max_d = ad; end
                end
                max_d_pm2 = max(max_d ^ (p_cur - 2.0), 1e-300)
                eps_rel = (nt == 1) ? 1e-6 : max(is_final ? 1e-15 : 1e-10, min(1e-6, 1e-3 * (prev_gnorm / max(g0, 1e-30))))
                eps_reg = eps_rel * max_d_pm2
            end

            E_cur, gnorm, grad, cond = eval_energy_grad(n, u, v, w, is_free, x, p_cur, eps_reg)
            if nt == 1
                g0 = max(gnorm, 1e-30)
            end
            prev_gnorm = gnorm
            if p_cur > 2.0 && gnorm <= stage_gtol * g0
                break
            end

            lin_rtol = if p_cur == 2.0
                is_final ? 1e-11 : 1e-7
            elseif is_final
                min(1e-2, max(1e-11, 0.05 * (gnorm / max(g0, 1e-30))))
            else
                1e-3
            end

            ts0 = time_ns()
            A_ff, d_pin, free_idx = build_free_adj_and_pin(n, u, v, cond, is_free)
            M_sddm = lap(A_ff) + spdiagm(0 => d_pin)
            sol_fn = approxchol_sddm(M_sddm; tol=lin_rtol, maxits=1000, verbose=false)
            total_setup_s += (time_ns() - ts0) * 1e-9

            ts1 = time_ns()
            dx_free = sol_fn(-grad[free_idx])
            total_solve_s += (time_ns() - ts1) * 1e-9
            total_nt += 1

            dx = zeros(Float64, n)
            @inbounds for (k, i) in enumerate(free_idx)
                dx[i] = dx_free[k]
            end

            slope = dot(grad, dx)
            if slope >= 0.0
                dx = -grad
                slope = dot(grad, dx)
            end

            alpha = 1.0
            if p_cur > 2.0
                inv_p = 1.0 / p_cur
                for _ls in 1:25
                    E_try = 0.0
                    @inbounds for e in 1:length(u)
                        d = (x[u[e]] + alpha * dx[u[e]]) - (x[v[e]] + alpha * dx[v[e]])
                        E_try += inv_p * w[e] * (abs(d) ^ p_cur)
                    end
                    if isfinite(E_try) && E_try <= E_cur + 1e-4 * alpha * slope
                        @. x = x + alpha * dx
                        break
                    end
                    alpha *= 0.5
                end
            else
                @. x = x + dx
            end
        end
    end

    wall_ms = (time_ns() - t0) * 1e-6
    return x, wall_ms, total_nt, total_setup_s * 1e3, total_solve_s * 1e3, timed_out
end

function main()
    # Args: bin_in_dir out_x_path out_json_path p_target max_wall_s
    in_dir = ARGS[1]
    out_x_path = ARGS[2]
    out_json_path = ARGS[3]
    p_target = parse(Float64, ARGS[4])
    max_wall_s = parse(Float64, ARGS[5])

    meta = JSON.parsefile(joinpath(in_dir, "meta.json"))
    n = Int(meta["n"])
    m = Int(meta["m"])

    u32 = Vector{Int32}(undef, m); read!(joinpath(in_dir, "u.bin"), u32)
    v32 = Vector{Int32}(undef, m); read!(joinpath(in_dir, "v.bin"), v32)
    w = Vector{Float64}(undef, m); read!(joinpath(in_dir, "w.bin"), w)
    f32 = Vector{Int32}(undef, n); read!(joinpath(in_dir, "is_free.bin"), f32)
    g_vals = Vector{Float64}(undef, n); read!(joinpath(in_dir, "g_vals.bin"), g_vals)

    u = Int.(u32) .+ 1
    v = Int.(v32) .+ 1
    is_free = Int.(f32)

    x, wall_ms, total_nt, setup_ms, solve_ms, timed_out = solve_plap_approxchol(
        n, u, v, w, is_free, g_vals, p_target, max_wall_s
    )
    open(out_x_path, "w") do io
        write(io, x)
    end
    res = Dict(
        "wall_ms" => wall_ms,
        "setup_ms" => setup_ms,
        "solve_ms" => solve_ms,
        "newton_steps" => total_nt,
        "timed_out" => timed_out,
        "julia_threads" => Threads.nthreads(),
    )
    open(out_json_path, "w") do io
        JSON.print(io, res, 2)
    end
end

main()
