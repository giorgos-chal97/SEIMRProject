module Neural 

using OrdinaryDiffEq
using Flux 
using NODEData
using Plots
using Optimisers
using SciMLSensitivity
using Parameters
using Functors
using ChaoticNDETools: DeviceArray,Device, ChaoticNDE
import ChaoticNDETools: DeviceArray

# Constants
const N = 1_000_000.0
const μ = 1/70/365
const σ = 1/5.0
const γ = 1/7.0



export SEIMR!, generate_seimr_data, prepare_loaders
export build_nn, build_model, neural_SEIMR!, loss
export run_neural_seimr













# ------------------------
# Classical SEIMR with seasonality
# ------------------------
function SEIMR!(du,u,p,t)
    S, E, I, M, R = u
    μ, c, α, γ, ω, β0, β1 = p
    β = β0 * (1 + β1*cos(2π*t/365))
    N = S + E + I + M + R
    
    du[1] = μ*N - c*β * I/N * S - μ*S
    du[2] = c*β * I/N * S - α*E - μ*E
    du[3] = α*E - γ*I - μ*I
    du[4] = γ*I - ω*M - μ*M
    du[5] = ω*M - μ*R
    return nothing
end

# ------------------------
# Generate synthetic SEIMR data
# ------------------------
function generate_seimr_data(; 
    u0 = [999_970.0, 20.0, 10.0, 0.0, 0.0],   # initial state
    p  = (1/70/365, 1.0, 1/5.0, 1/7.0, 1/10.0, 0.3, 0.1),  # parameters
    tspan = (0.0, 365.0*5),   # simulate 5 years
    dt = 7.0                  # sample weekly
)
    prob = ODEProblem(SEIMR!, u0, tspan, p)
    sol = solve(prob, Tsit5(), saveat=dt)
    return sol
end



# ------------------------
# Convert solution to NODEData loaders
# ------------------------
function prepare_loaders(sol; train_years=3, dt=7.0)
    N_train = Int((365*train_years)/dt)
    t_train = sol.t[1:N_train]
    t_valid = sol.t[N_train+1:end]

    data_train = Array(sol(t_train))
    data_valid = Array(sol(t_valid))

    train = NODEDataloader(Float32.(data_train), t_train, 2)
    valid = NODEDataloader(Float32.(data_valid), t_valid, 2)
    return train, valid
end





# ------------------------
# Neural transmission model
# ------------------------
function build_nn(n_hidden::Int=32)
    Chain(
        Dense(3, n_hidden, swish),
        Dense(n_hidden, n_hidden, swish),
        Dense(n_hidden, 1),
        x -> softplus.(x)
    )
end







# Neural SEIMR ODE
# ------------------------



function neural_SEIMR!(du, u, p, t, re)
    S, E, I, M, R = u
    nn_params = re(p)
    ψ = nn_params([t, S/N, I/N])[1]      # per-susceptible infection rate
    λ = ψ * I / N
    du[1] = μ*N - λ*S - μ*S
    du[2] = λ*S - σ*E - μ*E
    du[3] = σ*E - γ*I - μ*I
    du[4] = γ*I - μ*M
    du[5] = γ*I - μ*R
end

# Wrap neural ODE as ChaoticNDE
function build_model(u0; n_hidden=32,tspan=(0.0f0, 365.0f0))
    nn = build_nn(n_hidden)
    p, re = Optimisers.destructure(nn)
    node_prob = ODEProblem((du,u,p,t)->neural_seimr!(du,u,p,t,re),
                           u0, tspan, p)
    return ChaoticNDE(node_prob), p, re
end

# ------------------------
# Loss
# ------------------------
loss(m, x, y) = Flux.mse(m(x), y)



end #module























