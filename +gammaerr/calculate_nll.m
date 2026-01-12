function nll = calculate_nll(p, nv)

arguments (Input)
    p (1,:) double {mustBeReal}
    nv.Y (:,:) double {mustBeReal, mustBeNonnegative}
    nv.YHat (:,:) double {mustBeReal, mustBeNonnegative}
    nv.W (:,:) double {mustBeReal, mustBeNonnegative} = 1
end

arguments (Output)
    nll (1,1) double
end

%{
        CALCULATE_NLL Computes the Negative Log-Likelihood for Gamma Errors.
    
        Model:
            y ~ Gamma(k, theta) where Mean mu = k*theta.
            Reparameterized: y ~ Gamma(Shape=k, Scale=mu/k)
            
        PDF:
            f(y) = ( y^(k-1) * exp(-k*y/mu) ) / ( (mu/k)^k * Gamma(k) )
    
        Log-Likelihood (per sample):
            LL_i = (k-1)ln(y) - k*y/mu - k*ln(mu) + k*ln(k) - ln(Gamma(k))
    
        Negative Log-Likelihood (Weighted Sum):
            NLL = Sum[ W_i * ( ln(Gamma(k)) - k*ln(k) - (k-1)ln(y) + k*y/mu + k*ln(mu) ) ]
    
        Inputs:
            p - Parameter vector [parameters, k]
            Y - Observed data
            YHat - Predicted mean (mu)
            W - (Optional) Importance weights
%}

k = p(end);

% Guard clauses for domain violations
if k <= 0
    nll = Inf; return;
end

W = nv.W(:);
Y = nv.Y(:);
YHat = nv.YHat(:);

% Terms of the NLL equation
term_k = gammaln(k) - k*log(k);
term_y = -(k-1)*log(Y);
term_fit = k * (Y./YHat + log(YHat));

% Weighted Sum
nll = sum(W .* (term_k + term_y + term_fit));
end