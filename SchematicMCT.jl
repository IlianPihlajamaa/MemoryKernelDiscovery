import Pkg
Pkg.activate(".")
Pkg.instantiate()

using DelimitedFiles, CairoMakie, LaTeXStrings, Random, ColorSchemes
using Flux, ForwardDiff, Optimization, OptimizationPolyalgorithms, OptimizationOptimJL, LineSearches
using SymbolicRegression, SymbolicUtils, MLJ
using ModeCouplingTheory

mytheme = Theme( Axis = (
                xtickalign = 1,
                xminortickalign = 1,
                xticksmirrored = true,
                ytickalign = 1,
                yminortickalign = 1,
                yticksmirrored = true,
                xgridvisible=false,
                ygridvisible=false,  
                ), 
        fontsize=18)
mytheme = merge(mytheme, theme_latexfonts())
set_theme!(mytheme)
Random.seed!(123456)

# Solve the GLE with a given scalar memory kernel for underdamped dynamics
function SolveGLE(kernel)
    α = 0.0
    β = 1.0
    γ = 1.0
    δ = 0.0
    F0 = 1.0
    ∂F0 = 0.0
    equation = MemoryEquation(α, β, γ, δ, F0, ∂F0, kernel)
    solver = TimeDoublingSolver(N=2, Δt=1e-6, t_max=1e6, tolerance=1e-10, max_iterations=10^8)
    sol = ModeCouplingTheory.solve(equation, solver)
    F_output_array = sol.F
    K_output_array = sol.K
    t_output_array = sol.t
    return F_output_array, K_output_array, t_output_array
end

# neural network for the memory kernel
NN = f64(Chain(
    Dense((2 => 4),  Flux.tanh),
    Dense((4 => 4),  Flux.softplus),
    Dense((4 => 1),  Flux.softplus),
    first,
))
paramsNN, restruct = Flux.destructure(NN)


# memory kernel with neural network 
struct NNKernel{NN,F} <: ModeCouplingTheory.MemoryKernel
    params::NN
    restruct::F
    λ::Float64
end

function ModeCouplingTheory.evaluate_kernel(kernel::NNKernel, F, t)
    my_NN = kernel.restruct(kernel.params)
    K = my_NN([F, kernel.λ])
    return K
end

λ_list = [0.0, 2.0, 3.5, 3.9, 3.99, 4.01, 4.5, 6.0]

# Training data. The critical point is at lambda = 4.
# We use data for lambda = 2 and lambda = 6
Fdata = Vector{Float64}[]
tmin = 0.01
tmax = 100000.0
for λ in λ_list
    kernel = SchematicF2Kernel(λ)
    Fdata1, _, t = SolveGLE(kernel);
    push!(Fdata, Fdata1[tmin .< t .< tmax])
end


# loss function (we care only about the loss in the region 0.1 < t < 1000, since there the interesting stuff happens)
function loss(paramsNN, external_params)
    lambda_list, F_list, tbounds = external_params
    tmin, tmax = tbounds

    λ1 = lambda_list[1]
    kernel = NNKernel(paramsNN, restruct, λ1)
    F, _, t = SolveGLE(kernel)
    tmask = tmin .< t .< tmax

    l = sum((F[tmask] .- F_list[1]).^2)
    for (i,λ) in enumerate(lambda_list[2:end])
        kernel = NNKernel(paramsNN, restruct, λ)
        F, _, t = SolveGLE(kernel)
        l += sum((F[tmask] .- Fdata[i+1]).^2)
    end
    return l
end

# callback function for the optimization, to plot the solution every 10 iterations ("epochs")
t0 = time()
iter = 0
function callback(state, l)
    global iter += 1
    if iter % 10 != 0
        return false
    end

    fig = Figure(size=(500, 600))
    ax1 = Axis(fig[1, 1],
        xlabel=L"t",
        ylabel=L"\phi(t)",
        xscale=log10,
        limits=(tmin, tmax, 0, 1),
    )
    ax2 = Axis(fig[2, 1],
        xlabel=L"\phi(t)",
        ylabel=L"M(\phi(t), \lambda)",
        limits=(0, 1, 0, 6),
    )


    for (i, λ) in enumerate(λ_list)
        kernel = NNKernel(state.u, restruct, λ)
        F, _, t = SolveGLE(kernel)
        tmask = tmin .< t .< tmax
        scatter!(ax1, t[tmask][2:end], Fdata[i][2:end],
            label=L"data $\lambda = $(λ)",
            color=:black,
            markersize=8,
        )
        lines!(ax1, t[2:end], F[2:end],
            label=L"model $\lambda = $(λ)",
            linewidth=3,
            color=ColorSchemes.jet[1-(i-1)/6],
        )

        Ftry = range(0, 1, 50) |> collect
        modelperf = [evaluate_kernel(NNKernel(state.u, restruct, λ), F, nothing) for F in Ftry]
        trueperf = λ * Ftry.^2
        scatter!(ax2, Ftry, trueperf,
            label="Ground truth", markersize=8,
            color=:black)
        lines!(ax2, Ftry, modelperf,
            label="Network",
            color=ColorSchemes.jet[1-(i-1)/6],
            linewidth=3,
        )
    end
    lines!([10, 10], [10, 10], 
        color=:black,
        label="Network",
        linewidth=3,
    )
    axislegend(ax2, position=(0,1), fontsize=10, framevisible=false, merge=true)

    els = [LineElement(color = ColorSchemes.jet[1-(i-1)/6], linewidth=3) for (i, λ) in enumerate(λ_list)]
    vals = [L"\lambda = %$(λ)" for λ in λ_list]

    for (ax, label) in zip([ax1, ax2], ["(a)", "(b)"])
        text!(ax, 0, 0, text=label, offset=(10,14), align=(:left, :bottom), space=:relative)
    end


    Legend(fig[2, 1],
        els, vals,
        framevisible=false, tellwidth=false, rowgap=0, orientation=:horizontal, nbanks=4, halign=:left, tellheight=false)

    display(fig)
    save("Figs/fig_schem.pdf", fig)

    # show the iteration and loss
    println("Iteration: $(iter), Loss: $(round(l, digits=4))")
    return false
end

# train the neural network
println("Training the neural network")
optf = OptimizationFunction(loss, Optimization.AutoForwardDiff())
optprob = OptimizationProblem(optf, paramsNN, (
    λ_list, Fdata, (tmin, tmax)
))
# first we use Adam to get close to the minimum
@time begin
intermediate_NN_params = SciMLBase.solve(
    optprob, Optimisers.Adam(0.02),
    callback=callback,
    maxiters=200)
optprob2 = remake(optprob, u0=intermediate_NN_params.u)
# then we use BFGS to get to the minimum
final_NN_params = SciMLBase.solve(
    optprob2,
    Optim.BFGS(initial_stepnorm=0.2, linesearch=LineSearches.MoreThuente()),
    callback=callback,
    maxiters=200)

optprob3 = remake(optprob2, u0=final_NN_params.u)
final_NN_params = SciMLBase.solve(
    optprob3,
    Optim.BFGS(initial_stepnorm=0.1, linesearch=LineSearches.MoreThuente()),
    callback=callback,
    maxiters=300
)
end
# Symbolic regression
println("\n\nSymbolic regression of the memory kernel")

Nlambda = 50
test_lambdas = rand(10)*6
NF = 50
F = range(0, 1, NF) |> collect
X = zeros(2, Nlambda * NF)
y = zeros(Nlambda * NF)
for (i, λ) in enumerate(test_lambdas)
    kernel = NNKernel(final_NN_params, restruct, λ)
    for (j, Fval) in enumerate(F)
        X[1, (i-1) * NF + j] = Fval
        X[2, (i-1) * NF + j] = λ
        y[(i-1) * NF + j] = evaluate_kernel(kernel, Fval, nothing)
    end
end

X = X |> transpose |> Matrix{Float64}

model = SRRegressor(
    binary_operators=(+, *),
    unary_operators=(),
    parallelism=:serial,
    save_to_file=false,
    maxsize=10,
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

