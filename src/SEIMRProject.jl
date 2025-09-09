
__precompile__(false)

module SEIMRProject

include("types.jl")
include("functions.jl")
include("neural.jl")
include("run.jl")

using .Functions
using .Neural
using .Types
using .Run

export SEIMR!, SEIMR_original!, simulate_seimr 
export SEIMR_NN!, SEIMRModel,simulate_seimr_original 
export plot_seimr, plot_seimr_original
export compare_models, run_original_seimr
export run_modified_seimr
export plot_SEIMR_bifurcation, plot_phase, plot_seasonal, final_state
export run_bifurcation, run_phase, run_seasonal

export predict_neural_SEIMR, train_neural_SEIMR
export run_neural_seimr, run_beta_plot
export generate_seimr_data,prepare_loaders
export build_nn, build_model


end 

