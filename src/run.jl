
module Run

using Flux
using Plots
using OrdinaryDiffEq      # usually optional if using DifferentialEquations
using DifferentialEquations  # needed for ODEProblem
using Parameters
using NODEData
using JLD2
using Optimisers

using ..Neural: SEIMR!, generate_seimr_data,loss 
using ..Neural: prepare_loaders, build_nn 
using ..Neural : build_model, neural_SEIMR!


using ..Functions
using Plots

export run_original_seimr, run_seimr, compare_models
export run_modified_seimr
export run_bifurcation, run_phase, run_seasonal
export plot_bifurcation, plot_phase, plot_seasonal
export SEIMR!
export run_neural_seimr, run_beta_plot








##################################################################
#########################  SECTION 1: SEIMR   ######################
-


#Run Original SEIMR

function run_original_seimr()
    u0 = [9990.0, 10.0, 0.0, 0.0, 0.0]
    tspan = (0.0, 100.0)
    p = [ 3.0, 1.0, 0.1, 0.2, 0.2]  #[c, α, γ, ω, β0]
    
    sol = simulate_seimr_original(u0, p, tspan)
    
    # Plot all compartments
    plt = plot(sol.t, sol[1,:], label="S", lw=2,legend=:outerright)
    plot!(plt, sol.t, sol[2,:], label="E", lw=2)
    plot!(plt, sol.t, sol[3,:], label="I", lw=2)
    plot!(plt, sol.t, sol[4,:], label="M", lw=2)
    plot!(plt, sol.t, sol[5,:], label="R", lw=2)
    
    xlabel!("Time (days)")
    ylabel!("Population")
    title!("Original SEIMR Model")
    
    savefig(plt, "original_seimr.png")


    return plt
end







#Run modified SEIMR

function run_modified_seimr()
    
    
    p = [1 / (70*365), 3.0, 1.0, 0.1, 0.2, 0.2, 1.0]  # μ, c, α, γ, ω, β0, β1
    u0 = [9990.0, 10.0, 0.0, 0.0, 0.0]                # Initial population
    tspan = (0.0, 100.0) 
    
    sol_mod = simulate_seimr(u0, p, tspan)
    
    
    plt = plot(sol_mod.t, sol_mod[1,:], label="S", lw=2, legend=:outerright)
    plot!(plt, sol_mod.t, sol_mod[2,:], label="E", lw=2)
    plot!(plt, sol_mod.t, sol_mod[3,:], label="I", lw=2)
    plot!(plt, sol_mod.t, sol_mod[4,:], label="M", lw=2)
    plot!(plt, sol_mod.t, sol_mod[5,:], label="R", lw=2)
    
    xlabel!("Time (days)")
    ylabel!("Population")
    title!("Modified SEIMR Model")
   
    savefig(plt, "modified_seimr.png")
    
    return plt

end




    
#COMPARE MODIFIED_SEIMR VS ORIGINAL_SEIMR
#-----------------------------------------------------
#function compare_models()
    #u0 = [9990.0, 10.0, 0.0, 0.0, 0.0]
    #tspan = (0.0, 365.0)
    
   
    #sol_orig = simulate_seimr_original(u0, [0.1, 0.1, 3.0, 0.1, 0.1], tspan)
    
    
    #sol_mod  = simulate_seimr(u0, [0.1, 0.1, 3.0, 0.1, 0.2, 0.2], tspan)
    
    
    #plot(sol_orig.t, sol_orig[1,:], label="S original", lw=2,  legend=:outerright)
    #plot!(sol_mod.t, sol_mod[1,:], label="S SEIMR", lw=2, ls=:dash)
    #plot!(sol_orig.t, sol_orig[3,:], label="I original", lw=2)
    #plot!(sol_mod.t, sol_mod[3,:], label="I SEIMR", lw=2, ls=:dash)
    #plot!(sol_orig.t, sol_orig[5,:], label="R original", lw=2)
    #plot!(sol_mod.t, sol_mod[5,:], label="R SEIMR", lw=2, ls=:dash)
    
    #xlabel!("Time (days)")
    #ylabel!("Population")
    #title!("Comparison: Original SEIMR vs SEIMR")
   
#end










# Run Bifurcation Diagram
# Run SEIMR Bifurcation Diagram
function run_bifurcation(u0=[9990.0, 10.0, 0.0, 0.0, 0.0],
                         p=(0.0001, 0.1, 0.2, 0.1, 0.1, 0.3), 
                         β1_range=0.05:0.01:0.5,
                         tmax=5000.0, 
                         sample_window=1000.0)

    println("Running SEIMR bifurcation analysis...")

    plt = Functions.plot_SEIMR_bifurcation(β1_range; 
        u0=u0, p=p, tmax=tmax, sample_window=sample_window)

    display(plt)
    return plt
end










# Run Phase Portrait
 function run_phase(; 
        u0 = [0.99, 0.0, 0.01, 0.0, 0.0],
        μ = 1/(70*365),
        c = 3.0,
        α = 0.098,
        γ = 0.274,
        ω = 0.2,
        β0 = 4.93,
        β1 = 0.5,
        T = 10000.0,
        Ttr = 500.0
    )
    
    

      println("Running SEIMR phase portrait + time series...")

    # Call the updated plot_phase from Functions
plt1, plt2, plt_combined = Functions.plot_phase(u0 = u0, μ = μ, c = c, 
                           α = α, γ = γ, ω = ω,
                           β0 = β0, β1 = β1, T = T, Ttr = Ttr)
    
    display(plt1)
    display(plt2)
    display(plt_combined)
    
     # Save plots
    savefig(plt1, "time_series.png")
    savefig(plt2, "phase_portrait.png")
    savefig(plt_combined, "combined_plot.png")

    return plt1, plt2, plt_combined


end










# Run Seasonal Oscillations
function run_seasonal(u0=[9990.0, 10.0, 0.0, 0.0, 0.3], p=(0.0001, 0.1, 0.2, 0.1, 0.1, 0.3, 0.2), 
                     tspan=(0.0, 5000.0))
    
                     println("Running seasonal dynamics...")
    display(plot_seasonal(u0, p, tspan))
end



###Run all bifurcation,phase,seasonal
#function run_all_BPS()
   # println("Running bifurcation analysis...")
    #plt_bif = run_bifurcation()
    
    #println("Running phase portrait...")
   # plt_phase = run_phase()
    #println("Running seasonal dynamics...")
    #plt_seasonal = run_seasonal()
    
    #println("All simulations complete.")
    
    #return plt_bif, plt_phase, plt_seasonal
#end



function run_neural_seimr(; epochs=35, n_hidden=32, save_name="seimr-nde", reload=false)

    # 1. Generate synthetic data
    sol = Neural.generate_seimr_data()
    train, valid = Neural.prepare_loaders(sol)


    tspan = (0.0f0, Float32(valid.t[end]))
    
    # 2. Build neural ODE model
    u0 = Float32.(train.data[:,1])
    model, p, re = Neural.build_model(u0, n_hidden=n_hidden)

    # Reload if desired
    if reload
        println("Reloading parameters from $save_name ...")
        @load save_name p
        return model, p, re, sol, train, valid
    end

    # 3. Setup optimizer
    opt = Optimisers.AdamW(1f-3)
    opt_state = Optimisers.setup(opt, model)

    NN_train = min(length(train), 100)
    NN_valid = min(length(valid), 100)

    predictions = zeros(Float32, size(train.data,1), length(valid.t), epochs+1)
    predictions[:,:,1] = model((valid.t, valid[1][2]))

    println("Starting training...")

    # 4. Training loop
    for epoch in 1:epochs
        Flux.train!(model, train, opt_state) do m, t, x
            Neural.loss(m, (t,x), x)
        end

        train_err = mean([Neural.loss(model, train[i], train[i][2]) for i in 1:NN_train])
        valid_err = mean([Neural.loss(model, valid[i], valid[i][2]) for i in 1:NN_valid])

        predictions[:,:,epoch+1] = model((valid.t, valid[1][2]))

        println("Epoch $epoch | train=$train_err valid=$valid_err")

        if epoch % 5 == 0
            η = 1f-3 / (2^(epoch ÷ 5))
            Optimisers.adjust!(opt_state, η)
        end
    end

    # 5. Save parameters & predictions
    @save save_name p
    @save string(save_name, "-predictions.jld2") predictions

    # 6. Plot infected compartment
    pred = model((valid.t, valid[1][2]))
    plt = plot(valid.t, valid.data[3,:], lw=2, label="True I")
    plot!(valid.t, pred[3,:], lw=2, ls=:dash, label="NN I")
    xlabel!("Time (days)")
    ylabel!("Population")
    title!("SEIMR Neural ODE vs True Infected")
    display(plt)

    return model, p, re, sol, train, valid, predictions
end

















    
    
    
    
    
    
    
    
    
    
    
    
  



function run_beta_plot(nn, β0, β1; t_eval = 0f0:1f0:365f0)
    

    β_true = [β0 * (1 + β1 * cos(2π * Float32(t) / 365f0)) for t in t_eval]
    
    β_pred = [nn([sin(2π*Float32(t)/365f0), cos(2π*Float32(t)/365f0)])[1] for t in t_eval]

    plot(t_eval, β_true, label="True β(t)")
    plot!(t_eval, β_pred, label="Predicted β_hat(t)")
    xlabel!("Time (days)")
    ylabel!("Transmission rate")
    title!("Transmission rate β(t)")
end






end





