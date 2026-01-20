function H = calculate_hessian(p, nv)
arguments (Input)
    p (1,:) double {mustBeReal}
    nv.J (:,:) double {mustBeReal}
    nv.H_tensor (:,:,:) double {mustBeReal}
    nv.Y (:,:) double {mustBeReal, mustBeNonnegative}
    nv.YHat (:,:) double {mustBeReal, mustBeNonnegative}
    nv.W (:,:) double {mustBeReal} = 1
end
arguments (Output)
    H (:,:) double
end

%{
        CALCULATE_HESSIAN Computes the Hessian matrix of the Gamma NLL.
    
        1. H_pp (Model Params):
           From Gradient term: -W * k * R / mu^2
           Derivative w.r.t mu (for Gauss-Newton):
             d/d(mu) [ -k*(y-mu)/mu^2 ] 
             = -k * [ (-1*mu^2 - (y-mu)*2mu) / mu^4 ]
             = -k * [ -mu^2 - 2y*mu + 2mu^2 ] / mu^4
             Approx (Fisher Scoring / Expected Hessian): Replace y with E[y]=mu
             = -k * [ -mu^2 - 2mu^2 + 2mu^2 ] / mu^4 
             = k / mu^2
           
           Result: J' * diag(W * k/mu^2) * J
    
        2. H_kk (Shape):
           d/dk [ psi(k) - ln(k) - 1 ... ]
           = psi'(k) - 1/k
           (psi' is the trigamma function, computed via psi(1,k))
    
        3. H_pk (Cross term):
           d/dk [ Gradient_P ] = d/dk [ -J' * W * k * R / mu^2 ]
           = -J' * W * R / mu^2
%}

k = p(end);
Y = nv.Y(:);
YHat = nv.YHat(:);
YHat(YHat < eps) = eps;
W = nv.W(:);
R = Y - YHat;
n_sample = numel(Y);
n_param = numel(p)-1;

% Ensure W matches dimension for broadcasting if it was scalar 1
if isscalar(W) && n_sample > 1
    W = repmat(W, n_sample, 1);
end

% --- H_pp (Parameter-Parameter Block) ---
% 1. Gauss-Newton Term (Expected Hessian)
% Weighting factor is W * k / YHat^2
W_gn = diag(W .* k ./ (YHat.^2));
H_pp_term1 = nv.J' * W_gn * nv.J;

% 2. Newton Correction (Model curvature)
H_pp_term2 = zeros(n_param);
% d(Gradient_P)/d(YHat) = -(W * k * R) / YHat^2 (Derived from exact Hessian)
dCost_dYhat = -(W .* k .* R) ./ (YHat.^2);

for i = 1:n_sample
    H_pp_term2 = H_pp_term2 + dCost_dYhat(i) * squeeze(nv.H_tensor(i, :, :));
end
H_pp = H_pp_term1 + H_pp_term2;

% --- H_kk (Shape-Shape Block) ---
% psi(1, k) is the Trigamma function
H_kk = sum(W .* (psi(1, k) - 1/k));

% --- H_pk (Parameter-Shape Block) ---
H_pk = -nv.J' * (W .* R ./ (YHat.^2));

% Assemble Matrix
H = [H_pp,  H_pk; ...
    H_pk', H_kk];
end