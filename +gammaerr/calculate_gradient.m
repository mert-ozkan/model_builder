function G = calculate_gradient(p, nv)
arguments (Input)
    p (1,:) double {mustBeReal}
    nv.J (:,:) double {mustBeReal}
    nv.Y (:,:) double {mustBeReal, mustBeNonnegative}
    nv.YHat (:,:) double {mustBeReal, mustBeNonnegative}
    nv.W (:,:) double {mustBeReal} = 1
end
arguments (Output)
    G (:,1) double
end
%{
        CALCULATE_GRADIENT Computes the gradient of the Gamma NLL.
    
        1. Gradient w.r.t Model Parameters (theta):
           Chain rule: d(NLL)/d(theta) = d(NLL)/d(mu) * d(mu)/d(theta)
           
           NLL_i(mu) terms: k*y/mu + k*ln(mu)
           d(NLL_i)/d(mu) = -k*y/mu^2 + k/mu
                          = (k/mu) * (1 - y/mu)
                          = (k/mu^2) * (mu - y)
                          = -k * (y - mu) / mu^2
                          = -k * R / mu^2
           
           Result: J' * W * (-k * R / YHat^2)
    
        2. Gradient w.r.t Shape (k):
           d(NLL)/dk involves differentiating terms with k.
           d/dk [ ln(Gamma(k)) - k*ln(k) ] = psi(k) - (ln(k) + 1)
           d/dk [ -(k-1)ln(y) ] = -ln(y)
           d/dk [ k*y/mu + k*ln(mu) ] = y/mu + ln(mu)
           
           Summing these: psi(k) - ln(k) - 1 + y/mu + ln(mu) - ln(y)
%}

k = p(end);
Y = nv.Y(:);
YHat = nv.YHat(:);
% to prevent divide by 0
YHat(YHat < eps) = eps;
W = nv.W(:);
R = Y - YHat;

% --- Gradient w.r.t Model Parameters (P) ---
% Effective residual scaled by weights and variance structure (mu^2/k)
R_eff = W .* (k * R ./ (YHat.^2));

grad_vs_p_inner = -nv.J' * R_eff;

% --- Gradient w.r.t Shape (k) ---
grad_per_sample = psi(k) - log(k) - 1 + (Y./YHat) + log(YHat) - log(Y);
grad_vs_k = sum(W .* grad_per_sample);

G = [grad_vs_p_inner; grad_vs_k];
end