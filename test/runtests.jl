using Test
using SEIMRProject
using OrdinaryDiffEq, Flux, NODEData

# -----------------------
# Classical SEIMR Tests
# -----------------------

@testset "Classical SEIMR Tests" begin
    # Parameters
    p = [1 / (70 * 365), 3.0, 0.1, 0.1, 0.2, 0.2, 0.2]
    u0 = [9990.0, 10.0, 0.0, 0.0, 0.0]
    tspan = (0.0, 365.0)

    # Solve
    sol = simulate_seimr(u0, p, tspan)

    # Check solution length
    @test length(sol.t) == 366  # saveat=1 by default

    # Check population conservation (S+E+I+M+R)
    total_pop = sol[1,:] + sol[2,:] + sol[3,:] + sol[4,:] + sol[5,:]
    @test all(abs.(total_pop .- 10000.0) .< 1e-5)
end

# -----------------------
# Neural SEIMR Tests
# -----------------------

@testset "Neural ODE SEIMR Tests" begin
    # Float32 parameters
    μ  = 1f0/(70f0*365f0)
    c  = 3f0
    α  = 0.1f0
    γ  = 0.1f0
    ω  = 0.2f0
    β0 = 0.2f0
    β1 = 0.2f0

    numeric_params = Float32.([μ, c, α, γ, ω])
    u0f = Float32.([9990f0, 10f0, 0f0, 0f0, 0f0])
    dt = 1f0

    # Simple Neural Network
    nn = Flux.Chain(
        Flux.Dense(1,32,Flux.relu),
        Flux.Dense(32,32,Flux.relu),
        Flux.Dense(32,1,Flux.σ)
    )

    # Problem
    node_prob = ODEProblem((du,u,p,t)->SEIMR_NN!(du,u,p,t,nn), u0f, (0f0, dt), numeric_params)
    model = ChaoticNDE(node_prob)

    # Check output size
    t_eval = collect(0f0:1f0:dt)
    x0_batch = repeat(u0f, 1, length(t_eval))
    yhat = model((t_eval,x0_batch))
    @test size(yhat) == (5, length(t_eval))

    # Check that outputs are non-negative
    @test all(yhat .>= 0f0)
end