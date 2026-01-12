function nll = calculate_nll(p, nv)

arguments (Input)
    p (1,:) double {mustBeReal}
    nv.Y (:,:) double {mustBeReal} = []
    nv.YHat (:,:) double {mustBeReal} = []   
    nv.R (:,:) double {mustBeReal} = []
    nv.W (:,:) double {mustBeReal} = 1
end

arguments (Output)
    nll (1,1) double
end

%{
CALCULATE_NLL Computes the Negative Log-Likelihood for Gaussian Errors.

Objective:
    Minimizing the NLL for a Gaussian distribution with parameter sigma.
    The residuals are assumed to be weighted by W.
    
Derivation:
    Likelihood L = Product( (1/sqrt(2*pi*sigma^2)) * exp( - (W*R)^2 / (2*sigma^2) ) )
    Log-Likelihood LL = Sum( -ln(sigma) - (W*R)^2 / (2*sigma^2) ) + Constant
    Negative LL (NLL) = Sum( ln(sigma) + (W*R)^2 / (2*sigma^2) )

Formula:
    NLL = Sum[ (W_i * R_i)^2 / (2 * sigma^2) + ln(sigma) ]

Inputs:
    p - Parameter vector [parameters, sigma]
    R - Residual vector (Y - YHat)
    W - (Optional) Weight vector/matrix.
%}

sigma = p(end);

if ~(isempty(nv.Y) | isempty(nv.YHat))
    nv.R = nv.Y - nv.YHat;
elseif isempty(nv.R)
    error("Either specify R (residuals) or Y and YHat (data, prediction).");
end
% Apply residual weights
wR = nv.R(:) .* nv.W(:);

% Compute NLL
% Note: We sum the log(sigma) term for each data point to keep scaling consistent
nll = sum( (wR.^2) / (2 * sigma^2) + log(sigma) );
end