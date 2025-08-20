import Pkg
Pkg.activate(".")
Pkg.instantiate()

using DelimitedFiles, CairoMakie, LaTeXStrings, Random, ColorSchemes
using Flux, ForwardDiff, Optimization, OptimizationPolyalgorithms, OptimizationOptimJL, LineSearches
using SymbolicRegression, SymbolicUtils, MLJ
using ModeCouplingTheory
using BSON
using Dierckx


mytheme = Theme(Axis=(
        xtickalign=1,
        xminortickalign=1,
        xticksmirrored=true,
        ytickalign=1,
        yminortickalign=1,
        yticksmirrored=true,
        xgridvisible=false,
        ygridvisible=false,
    ),
    fontsize=18)
mytheme = merge(mytheme, theme_latexfonts())
set_theme!(mytheme)

seed = 123479
Random.seed!(seed)

Ts = [1.0, 1.5, 2.0, 3.0]
k = 7.0
D0s = copy(Ts)
N = 2000
# homedir = "D:/Program Files/OneDrive - TU Eindhoven/"
homedir = "D:/OneDrive - TU Eindhoven/"
kerneldir = "$(homedir)PhD Project/Simulations/WCA/Data Analysis/"
datapath = joinpath(homedir, "PhD project", "Simulations", "WCA", "Data Analysis", "Averaged Data")

function SolveGLE(kernel, Ω, Sk; verbose=false)
    α = 0.0
    β = 1.0
    γ = Ω
    δ = 0.0
    F0 = Sk
    ∂F0 = 0.0 * Sk
    equation = MemoryEquation(α, β, γ, δ, F0, ∂F0, kernel)
    solver = TimeDoublingSolver(N=4, Δt=1e-6, t_max=1e2, tolerance=1e-6, max_iterations=10^7, verbose=verbose)
    sol = ModeCouplingTheory.solve(equation, solver)
    F_output_array = sol.F
    K_output_array = sol.K
    t_output_array = sol.t
    return F_output_array, K_output_array, t_output_array
end

fig2 = Figure(size=(800, 600))
ax2 = Axis(fig2[1, 1],
    xlabel=L"t",
    ylabel=L"F(t)",
    xscale=log10,
    limits=(1e-3, 1e1, 0, 3.0),
)

F_datas = Dict{Float64,Vector{Float64}}()
K_MCT_splines = Dict{Float64,Spline1D}()
F_MCTs = Dict{Float64,Vector{Float64}}()
K_MCTs = Dict{Float64,Vector{Float64}}()
ts = Dict{Float64,Vector{Float64}}()
Sks = Dict{Float64,Float64}()
FSCMTS = Dict{Float64,Vector{Float64}}()


colors = reverse([:blue, :red, :green, :orange])
for (iT, T) in enumerate(Ts)
    D0 = D0s[iT]
    tKmct = readdlm(kerneldir * "Averaged Data/Kmct/Kmct_T_$T.txt", ',')[:, 1][2:end]
    Kmct = readdlm(kerneldir * "Averaged Data/Kmct/Kmct_T_$T.txt", ',')[:, 2][2:end]

    k_Sk = readdlm(datapath * "/S/Sk_T_$T.txt", ',')[:, 1]
    Sk = readdlm(datapath * "/S/Sk_T_$T.txt", ',')[:, 2]
    kmax_mct = 40.0
    Nkmct = 100
    dk_mct = kmax_mct / Nkmct
    k_mct = range(dk_mct/2, kmax_mct-dk_mct/2, length=Nkmct) |> collect
    Skmct = Spline1D(k_Sk, Sk).(k_mct)

    # interpolate Sk to k=7.0
    Sk_interp = Spline1D(k_Sk, Sk)
    Sk = Sk_interp(k)

    Ω = k^2 * D0 / Sk
    kernel = InterpolatingKernel(tKmct, Kmct)

    Fmctsol, Kmctsol, tmctsol = SolveGLE(kernel, Ω, Sk; verbose=true)
    Kmct_spline = Spline1D(tmctsol, Kmctsol)

    lines!(ax2, tmctsol[2:end], Fmctsol[2:end], color=colors[iT], linewidth=2, label="MCT, T= $T")

    # actual F data 
    k_array = readdlm(kerneldir * "Averaged Data/Ffull/k_array.txt")[:]
    t_array = readdlm(kerneldir * "Averaged Data/Ffull/t_array.txt")[:]
    Ffull = readdlm(kerneldir * "Averaged Data/Ffull/F_T_$T.txt", ',')

    # interpolate to k=7.0

    Finterp = Spline2D(t_array, k_array, Ffull)
    F_k_7 = Finterp.(tmctsol, k)

    scatter!(ax2, tmctsol[2:end], F_k_7[2:end], color=colors[iT], label="T = $T", markersize=8)

    # solve self_consistent MCT


    kernel = ModeCouplingKernel(1.0, T, 1.0, k_mct, Skmct)
    Fscmctsol, _, _ = SolveGLE(kernel, k_mct.^2 * D0 ./ Skmct, Skmct; verbose=true)

    # find index closest to k 
    idx = findfirst(x -> x >= k, k_mct)



    F_datas[T] = F_k_7
    K_MCT_splines[T] = Kmct_spline
    F_MCTs[T] = Fmctsol
    K_MCTs[T] = Kmctsol
    ts[T] = tmctsol
    Sks[T] = Sk
    FSCMTS[T] = [Fscmctsol[it][idx] for it in eachindex(Fscmctsol)]
end

axislegend(ax2, position=(1, 1), fontsize=10, framevisible=false)
display(fig2)

# neural network for the memory kernel
NN = f64(Chain(
    Dense((2 => 4), Flux.elu, bias=true), #1 = F, #2 = T
    Dense((4 => 8), Flux.elu, bias=true),
    Dense((8 => 8), Flux.elu, bias=true),
    Dense((8 => 4), Flux.elu, bias=true),
    Dense((4 => 4), Flux.elu, bias=true),
    Dense((4 => 1), Flux.elu, bias=true),
    first,
))

paramsNN, restruct = Flux.destructure(NN)
paramsNN .*= 0.01
# memory kernel with neural network 
struct CorrectionNNKernel{NN,F} <: ModeCouplingTheory.MemoryKernel
    params::NN
    restruct::F
    T::Float64
    S::Float64
    K_spline::Spline1D
end

function ModeCouplingTheory.evaluate_kernel(kernel::CorrectionNNKernel, F, t)
    T = kernel.T
    K_spline = kernel.K_spline  # get the spline for the current temperature T
    my_NN = kernel.restruct(kernel.params)
    S = kernel.S
    K = K_spline(t) - my_NN([F / S, T]) * F / S
    return K
end

function loss_at_T(T, paramsNN, KMCT_splines, F_datas, Sks, k, tmin, tmax)
    F_data = F_datas[T]
    Kmct_spline = KMCT_splines[T]
    Sk = Sks[T]
    # calculate the loss
    kernel = CorrectionNNKernel(paramsNN, restruct, T, Sk, Kmct_spline)
    Ω = k^2 * T / Sk
    F, _, t = SolveGLE(kernel, Ω, Sk; verbose=false)
    tmask = tmin .< t .< tmax
    l = sum((F[tmask] .- F_data[tmask]) .^ 2)
    if isnan(l) || isinf(l)
        return 1e10  # return a large number if the loss is NaN or Inf
    end
    return l
end


function loss(paramsNN, external_params)
    KMCT_splines, Ts, F_datas, tbounds, Sks, k = external_params
    tmin, tmax = tbounds

    L = loss_at_T(Ts[1], paramsNN, KMCT_splines, F_datas, Sks, k, tmin, tmax)
    for T in Ts[2:end]
        L += loss_at_T(T, paramsNN, KMCT_splines, F_datas, Sks, k, tmin, tmax)
    end

    return L
end


function callback(state, l)
    # plot the result: 
    # panel 1, is {F_data, F_mct, F_mct+corr} vs t
    # panel 2 is {K_mct, K_corr, K_mct+corr} vs t 
    # panel 3 is K_corr vs F 
    println("Iteration: $(state.iter), Loss: $(round(l, digits=8))")
    if state.iter % 10 != 0
        return false
    end

    fig = Figure(size=(1600, 600))

    ax1 = Axis(fig[1, 1],
        xlabel=L"t",
        ylabel=L"F(t)",
        xscale=log10,
        limits=(1e-4, 1e1, nothing, nothing),
    )
    ax2 = Axis(fig[1, 2],
        xlabel=L"t",
        ylabel=L"K(t)",
        xscale=log10,
        limits=(1e-4, 1e1, nothing, nothing),
    )
    ax3 = Axis(fig[1, 3],
        xlabel=L"F(t)",
        ylabel=L"F*NN(F(t))",
        limits=(0, 3.0, nothing, nothing),
    )
    ax4 = Axis(fig[1, 4],
        xlabel=L"F(t)/S",
        ylabel=L"F*NN(F(t))",
        limits=(0, 1.0, nothing, nothing),
    )

    for T in Ts
        tmctsol = ts[T]
        Kmctsol = K_MCTs[T]
        F_k_7 = F_datas[T]
        Kmct_spline = K_MCT_splines[T]
        Fmctsol = F_MCTs[T]
        Sk = Sks[T]
        # plot the data
        lines!(ax1, tmctsol[2:end], F_k_7[2:end], color=:orange, linewidth=2, label="data")
        lines!(ax1, tmctsol[2:end], Fmctsol[2:end], color=:green, linewidth=2, label="MCT")
        kernel = CorrectionNNKernel(state.u, restruct, T, Sk, Kmct_spline)
        Ω = k^2 * T / Sk
        F_corr, _, t_corr = SolveGLE(kernel, Ω, Sk; verbose=false)
        lines!(ax1, t_corr[2:end], F_corr[2:end], color=:red, linewidth=2, label="Full model", linestyle=:dash)


        lines!(ax2, tmctsol[2:end], Kmctsol[2:end], color=:blue, linewidth=2, label="MCT")
        Kmct_and_corr = ModeCouplingTheory.evaluate_kernel.((kernel,), F_corr, t_corr)
        K_corr = Kmct_and_corr .- Kmctsol
        lines!(ax2, t_corr[2:end], K_corr[2:end], color=:red, linewidth=2, label="NN correction")
        lines!(ax2, t_corr[2:end], Kmctsol[2:end] .+ K_corr[2:end], color=:purple, linewidth=2, label="Full model")

        F_try = range(0, Sk, 50) |> collect
        my_NN = restruct(state.u)
        K_try = [F / Sk * my_NN([F / Sk, T]) for F in F_try]

        lines!(ax3, F_try, K_try, label="T = $T")

        lines!(ax4, F_try ./ Sk, K_try, label="T = $T")
    end
    axislegend(ax1, position=(0, 0), fontsize=10, framevisible=false, merge=true)
    axislegend(ax2, position=(1, 1), fontsize=10, framevisible=false, merge=true)
    axislegend(ax3, position=(0, 0), fontsize=10, framevisible=false, merge=true)

    display(fig)
    save("Figs/SimulationKernelCorrection.png", fig)

    return false
end

optf = OptimizationFunction(loss, Optimization.AutoForwardDiff())

optprob = OptimizationProblem(optf, paramsNN, (
    K_MCT_splines, Ts, F_datas, (1e-4, 1e1), Sks, k
))

@time begin
    intermediate_NN_params = SciMLBase.solve(
        optprob, Optimisers.Adam(0.1),
        callback=callback,
        maxiters=100)

    optprob = remake(optprob, u0=intermediate_NN_params)

    final_NN_params = SciMLBase.solve(
        optprob, Optimisers.Adam(0.01),
        callback=callback,
        maxiters=200)

    optprob = remake(optprob, u0=final_NN_params)
    final_NN_params = SciMLBase.solve(
        optprob, Optimisers.Adam(0.001),
        callback=callback,
        maxiters=200)
end

# Symbolic regression
println("\n\nSymbolic regression of the memory kernel")

# X = zeros(2, NT * NF)
Fs = Float64[]
Temps = Float64[]
y = Float64[]
M = 10^4
for i = 1:M
    F = rand()
    T = rand() * (maximum(Ts) - minimum(Ts)) + minimum(Ts)
    push!(Fs, F)
    push!(Temps, T)
    push!(y, NN([F, T]) * F)
end
X = hcat(Fs, Temps)


model = SRRegressor(
    binary_operators=(+, *),
    unary_operators=(inv),
    parallelism=:multithreading,
    save_to_file=false,
    maxsize=40,
    populations=50,
    population_size=25
)

mach = machine(model, X, y)
fit!(mach)
r = report(mach)

for i in 1:length(r.scores)
    println("Score for model $(i): $(r.scores[i])")
    println("loss: $(r.losses[i])")
    println("Model $(i): y=$(r.equations[i])")
    println()
end

# Use the best model
println("Best model is $(r.best_idx) with score $(r.scores[r.best_idx])")
@show r.equations[r.best_idx]


f(x1, x2) = 29.2552 * x1^2 - 182.666 * x1^4 + 590.045x1^6 - 381.589x1^7 -
            6.52089x1^4 * x2

# memory kernel with correction
struct CorrectionKernel <: ModeCouplingTheory.MemoryKernel
    T::Float64
    K_spline::Spline1D
    Sk::Float64
end

function ModeCouplingTheory.evaluate_kernel(kernel::CorrectionKernel, F, t)
    T = kernel.T
    K_spline = kernel.K_spline  # get the spline for the current temperature T
    K = K_spline(t) - f(F / kernel.Sk, T)  # apply the symbolic regression function
    return K
end

# plot again
begin
    fig3 = Figure(size=(1200, 400))

    ax1 = Axis(fig3[1:2, 1],
        xlabel=L"t",
        ylabel=L"F(k,t)",
        xscale=log10,
        xminorticksvisible=true,
        xminorticks=IntervalsBetween(9),
        limits=(1e-3, 1e0, 0, 3.0),
    )

    ax2 = Axis(fig3[1, 2],
        xlabel=L"t",
        ylabel=L"M(k,t)",
        xscale=log10,
        limits=(1e-4, 1e0, 1, 500),
        xlabelvisible=false,
        xticklabelsvisible=false,
        xminorticksvisible=true,
        xminorticks=IntervalsBetween(9),
    )

    ax2_2 = Axis(fig3[2, 2],
        xlabel=L"t",
        ylabel=L"-M_\mathrm{corr}(k,t)",
        xscale=log10,
        limits=(1e-4, 1e0, -50, 0),
        xminorticksvisible=true,
        xminorticks=IntervalsBetween(9),
    )

    ax3 = Axis(fig3[1:2, 3],
        xlabel=L"\phi(k,t)",
        ylabel=L"M_\mathrm{corr}(k,t)",
        limits=(0, 1.0, 0, 45.0),
    )

    lines!(ax3, [0, -1], [0, -1], color=:black, linestyle=:dash, linewidth=3, label=L"Pareto-optimal fit $M_\mathrm{corr}$")

    for (iT, T) in enumerate(reverse(Ts))
        tmctsol = ts[T]
        Kmctsol = K_MCTs[T]
        F_k_7 = F_datas[T]
        Kmct_spline = K_MCT_splines[T]
        Fmctsol = F_MCTs[T]
        Sk = Sks[T]
        FSCMCT = FSCMTS[T]  
        shift = (iT - 1)/8

        # plot the data
        lines!(ax1, tmctsol[2:end], FSCMCT[2:end] , color=:black, linewidth=2, label=L"\mathrm{MCT}[\phi]", linestyle=:dot)
        lines!(ax1, tmctsol[2:end], Fmctsol[2:end] , color=:black, linewidth=2, label=L"\mathrm{MCT}[\phi_\mathrm{sim}]", linestyle=:dash)
        kernel = CorrectionKernel(T, Kmct_spline, Sk)
        Ω = k^2 * T / Sk
        F_corr, _, t_corr = SolveGLE(kernel, Ω, Sk; verbose=false)
        lines!(ax1, t_corr[2:end], F_corr[2:end] , color=:black, linewidth=2, label="Full model")
        scatter!(ax1, tmctsol[2:3:end], F_k_7[2:3:end] , color=colors[iT], label=L"T = %$T", markersize=12)


        Kmct_and_corr = ModeCouplingTheory.evaluate_kernel.((kernel,), F_corr, t_corr)
        K_corr = Kmct_and_corr .- Kmctsol
        K_Np = [-restruct(final_NN_params)([F / Sk, T]) * F / Sk for F in F_corr] |> collect
        lines!(ax2_2, t_corr[2:end], K_Np[2:end], color=colors[iT], linewidth=3, label=L"\phi N_\mathbf{p}(\phi,%$(T))")
        lines!(ax2_2, t_corr[2:end], K_corr[2:end], color=:black, linewidth=3, linestyle=:dash)

        if iT == 1 || iT == 4
            lines!(ax2, tmctsol[2:end], Kmctsol[2:end], color=colors[iT], linewidth=3, label=L"M_\mathrm{MCT}[\phi_\mathrm{sim}],\, T=%$T", linestyle=:dash)
            lines!(ax2, t_corr[2:end], Kmctsol[2:end] .+ K_corr[2:end], color=colors[iT], linewidth=3, label="Full model")
        end

        F_try = range(0, 1.0, 50) |> collect

        # NN
        my_NN = restruct(final_NN_params)
        K_try_NN = [my_NN([F, T]) * F for F in F_try]

        lines!(ax3, F_try, K_try_NN, label=L"\phi N_\mathbf{p}(\phi,T=%$(T))", color=colors[iT], linewidth=3)
        K_try = f.(F_try, T)
        lines!(ax3, F_try, K_try, label=L"Pareto-optimal fit $M_\mathrm{corr}$", color=:black, linewidth=3, linestyle=:dash)
    end

    # lines!(ax2_2, [1, 2], [100, 100], color=:black, linewidth=3, label=L"N_\mathbf{p}(\phi,T)")
    lines!(ax2_2, [1, 2], [100, 100], color=:black, linewidth=3, label=L"M_\mathrm{corr}", linestyle=:dash)
    axislegend(ax1, position=(0, 0), fontsize=10, framevisible=false, merge=true, patchsize=(30, 20), rowgap=-2)
    axislegend(ax2, position=(1, 1), fontsize=10, framevisible=false, patchsize=(30, 20))
    axislegend(ax2_2, position=(1.05, -0.1), fontsize=10, framevisible=false, merge=true, patchsize=(20, 20), rowgap=0)
    axislegend(ax3, position=(0, 1), fontsize=10, framevisible=false, merge=true, patchsize=(30, 20))

    labels = [ "(b)", "(d)"]
    for (ax, label) in zip([ax2,  ax3], labels)
        xpos = 1.0
        ypos = 0.0
        text!(ax, xpos, ypos, text=label, align=(:right, :bottom), offset=(-10, 10), space=:relative)
    end

    labels = [ "(a)", "(c)"]
    for (ax, label) in zip([ax1, ax2_2], labels)
        xpos = 1.0
        ypos = 1.0
        text!(ax, xpos, ypos, text=label, align=(:right, :top), offset=(-10, -10), space=:relative)
    end

    rowgap!(fig3.layout, 0)

    save("Figs/SimulationKernelCorrection.png", fig3)
    save("Figs/SimulationKernelCorrection.pdf", fig3)
    display(fig3)
end