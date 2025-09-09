module Types

export SEIMRModel

struct SEIMRModel
    μ::Float32
    c::Float32
    α::Float32
    γ::Float32
    ω::Float32
    β0::Float32
    β1::Float32
end


# SEIMR Initial Conditions
#struct SEIMRModel
    #u0::Vector{Float64}   # initial populations [S, E, I, M, R]
    #p::SEIMRParams        # parameters
    #tspan::Tuple{Float64, Float64} # time span
#end

#export SEIMRParams, SEIMRModel


end # module