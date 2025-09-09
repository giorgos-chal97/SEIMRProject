module Functions

import Plots
const PLT = Plots
using Flux
#using Plots
using OrdinaryDiffEq      # usually optional if using DifferentialEquations
using DifferentialEquations  # needed for ODEProblem
using Parameters
using NODEData
using CairoMakie

export SEIMR!, SEIMR_original!, simulate_seimr, simulate_seimr_original
export plot_seimr, plot_seimr_original
export plot_phase, plot_SEIMR_bifurcation, plot_seasonal








############ Original SEIMR without Seasonality β(t) = β0 (constant)################

function SEIMR_original!(du, u, p, t)
    S, E, I, M, R = u
    c, α, γ, ω, β0 = p
    β = β0 
    N = S + E + I + M + R
    
    du[1] = - c*β * I/N * S         #S
    du[2] = c*β * I/N * S - α*E     #E
    du[3] = α*E - γ*I               #I
    du[4] = γ*I - ω*M               #M
    du[5] = ω*M                     #R
    
    return nothing
end



#Simulate original Model

function simulate_seimr_original(u0, p, tspan)
    prob = ODEProblem(SEIMR_original!, u0, tspan, p)
    sol = solve(prob, Tsit5(), saveat=1.0)
    return sol
end



#Plot original SEIMR
function plot_seimr_original(sol; title_text="SEIMR original")
    t = sol.t

    PLT.plot(t, sol[1, :], label = "S", legend =:outterright)
    PLT.plot!(t, sol[2, :], label = "E")
    PLT.plot!(t, sol[3, :], label = "I")
    PLT.plot!(t, sol[4, :], label="M")
    PLT.lot!(t, sol[5, :], label="R")
    xlabel!("Time(days)")
    ylabel!(title_text)
    
end















############# SEIMR ODE function with seasonality########################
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

# Simulate SEIMR ODE
function simulate_seimr(u0, p, tspan)
    prob = ODEProblem(SEIMR!, u0, tspan, p)
    sol = solve(prob, Tsit5(), saveat=1.0)
    return sol
end

#  Plot SEIMR solution
function plot_seimr(sol)
    PLT.plot(sol.t, sol[1, :], label="S (Susceptible)", legend=:outerright)
    PLT.plot!(sol.t, sol[2, :], label="E (Exposed)")
    PLT.plot!(sol.t, sol[3, :], label="I (Infectious)")
    PLT.plot!(sol.t, sol[4, :], label="M (Medically Symptomatic)")
    PLT.plot!(sol.t, sol[5, :], label="R (Recovered)")
    xlabel!("Time (days)")
    ylabel!("Population")
    title!("SEIMR Model Simulation")
end













############## COMPARE MODELS###################################

function compare_models()
    u0 = [.99, 0, 0.01, 0.0, 0.0]
    tspan = (0.0, 365.0)
    
    # Solve the original model
    sol_orig = simulate_seimr_original(u0, [0.1, 0.1, 3.0, 0.1, 0.1], tspan)
    
    # Solve the SEIMR model (modified)
    sol_mod  = simulate_seimr(u0, [0.1, 0.1, 3.0, 0.1, 0.2, 0.2], tspan)
    
    # Plot comparison
    PLT.plot(sol_orig.t, sol_orig[1,:], label="S original", lw=2)
    PLT.plot!(sol_mod.t, sol_mod[1,:], label="S SEIMR", lw=2, ls=:dash)
    PLT.plot!(sol_orig.t, sol_orig[3,:], label="I original", lw=2)
    PLT.plot!(sol_mod.t, sol_mod[3,:], label="I SEIMR", lw=2, ls=:dash)
    PLT.plot!(sol_orig.t, sol_orig[5,:], label="R original", lw=2)
    PLT.plot!(sol_mod.t, sol_mod[5,:], label="R SEIMR", lw=2, ls=:dash)
    
    xlabel!("Time (days)")
    ylabel!("Population")
    title!("Comparison: Original SEIMR vs SEIMR")
    legend(:outerright)
end



#"Simulate for a long time and return approximate equilibrium"
function final_state(u0, p; tmax=5000.0)
    prob = ODEProblem(SEIMR!, u0, (0.0, tmax), p)
    sol = solve(prob, Tsit5(), saveat=tmax)
    return sol.u[end]
end














#"Plot bifurcation diagram by varying β1"

function plot_SEIMR_bifurcation(β1_range; 
    u0 = [9990.0, 10.0, 0.0, 0.0, 0.0], 
    p = (0.0001, 0.1, 0.2, 0.1, 0.1, 0.3), 
    tmax = 5000.0, 
    sample_window = 1000.0)

    μ, c, α, γ, ω, β0 = p
    
    fig = Figure(resolution = (1000, 600))
    ax = Axis(fig[1, 1], xlabel="β1", ylabel="I", 
    title="SEIMR Bifurcation Diagram")


    
    for β1 in β1_range
        pp = (μ, c, α, γ, ω, β0, β1)
        
        prob = ODEProblem(SEIMR!, u0, (0.0, tmax), pp)
        sol = solve(prob, Tsit5(), saveat=1.0)

        # Sample long-term dynamics
        idxs = findall(t -> t > (tmax - sample_window), sol.t)
       
        I_vals =I_vals = sol[3, idxs] ./ sum(sol[:, idxs], 
                        dims=1)                               #sol[3, idxs] ./ (sol[1, idxs] .+ sol[2, idxs] .+ sol[3, idxs] .+ sol[4, idxs] .+ sol[5, idxs])

        x_vals = fill(β1, length(I_vals)) .+ 0.001 .* randn(length(I_vals))


        # Scatter plot
        CairoMakie.scatter!(ax, x_vals, vec(I_vals); markersize=2, color=:blue, alpha=0.4) #CairoMakie.scatter!(ax, fill(β1, length(I_vals)), I_vals;
        #markersize=2,color=:blue, alpha=0.4)
    end

    return fig
end




















#"Plot phase portrait in (S,I) space"
function plot_phase(; 
    u0 = [0.99, 0.0, 0.01, 0.0, 0.0],
    μ  = 1/(70*365),
    c  = 3.0,
    α  = 0.3,
    γ  = 0.14,
    ω  = 0.2,
    β0 = 1.5,
    β1 = 0.02,
    T  = 10000.0,
    Ttr= 500.0
)
    
    p = [μ, c, α, γ, ω, β0, β1]

    
    cb = PositiveDomain(zeros(5), abstol=1e-12)


    # Transient integration to remove initial adjustment
    prob_transient = ODEProblem(SEIMR!, u0, (0.0, Ttr), p)
    sol_transient = solve(prob_transient, Vern9(), 
                    abstol=1e-15, reltol=1e-15, callback=cb)


    # Use final state as initial condition
    u1 = sol_transient[end]
    prob = ODEProblem(SEIMR!, u1, (0.0, T), p)
    sol = solve(prob, Vern9(), saveat=0.01, 
          abstol=1e-15, reltol=1e-15, callback=cb)


    # Normalize by total population
    N = sol[1,:] + sol[2,:] + sol[3,:] + sol[4,:] + sol[5,:]
    S = sol[1,:] ./ N
    I = sol[3,:] ./ N



    # Avoid log(0) errors
    eps = 1e-12
    S_log = -log.(S .+ eps)
    I_log = -log.(I .+ eps)


    # Time series plot
    plt1 = PLT.plot(sol.t, -log.(I .+ eps), lw=2, xlabel="Time (days)", 
            ylabel="-log(I)", title="Infectious over time",
            tight_layout=false)


    # Phase portrait: log(S) vs log(I)
    plt2 = PLT.plot(S_log, I_log, lw=2, xlabel="-log(S)", 
           ylabel="-log(I)", title="SEIMR Phase portrait",
           tight_layout=false)
  
           
    #Combine plot
    plt_combined = PLT.plot(plt1, plt2, layout=(1,2), size=(1200,500),
                   tight_layout=false)

    return plt1, plt2, plt_combined
end











#function plot_phase(S::Vector, I::Vector; xlabel="-log(S)", ylabel="-log(I)", title="Phase Portrait")
    #plot(S, I, lw=2, xlabel=xlabel, ylabel=ylabel, title=title)
#end

#"Simulate seasonal forcing"































end #module