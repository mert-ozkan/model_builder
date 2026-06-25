function H = calculate_hessian(p, nv)
arguments (Input)
    p (1,:) {mustBeReal}
    nv.J (:,:) {mustBeReal}
    nv.H_tensor (:,:,:) {mustBeReal}
    nv.Y (:,:) {mustBeReal} = []
    nv.YHat (:,:) {mustBeReal} = []
    nv.R (:,:) {mustBeReal} = []
    nv.W (:,:) {mustBeReal} = 1
end
arguments (Output)
    H (:,:)
end

if ~isempty(nv.Y) && ~isempty(nv.YHat)
    nv.R = nv.Y - nv.YHat;
elseif isempty(nv.R)
    error("Either specify R (residuals) or Y and YHat (data, prediction).");
end

if isscalar(nv.W)
    nv.W = ones(size(nv.R));
end

sigma = p(end);
R = nv.R(:);
H_tensor = nv.H_tensor;
J = nv.J;
n_sample = numel(R);
n_param = size(J, 2);
W2 = nv.W(:).^2;

% --- H_pp (Parameter-Parameter Block) ---
% 1. Gauss-Newton approximation term (memory-efficient element-wise scaling)
H_pp_term1 = (1/sigma^2) * (J' * (W2 .* J));

% 2. Full Newton correction term (Curvature of the model)
dCost_dYhat = -(W2 .* R) / sigma^2;

% Flatten spatial dims of Hessian: (n_sample, n_param^2)
H_flat = reshape(H_tensor, n_sample, n_param * n_param);

% Perform weighted sum via matrix multiplication: (1 x n_sample) * (n_sample x P^2) -> (1 x P^2)
H_weighted_flat = dCost_dYhat' * H_flat;

% Reshape back to (n_param, n_param)
H_pp_term2 = reshape(H_weighted_flat, n_param, n_param);

H_pp = H_pp_term1 + H_pp_term2;

% --- H_ss (Sigma-Sigma Block) ---
SSR = sum(W2 .* R.^2);
H_ss = (3 * SSR) / sigma^4 - n_sample / sigma^2;

% --- H_ps (Parameter-Sigma Block) ---
H_ps = J' * ( (2 * (W2 .* R)) / sigma^3 );

% Assemble Matrix
H = [H_pp,  H_ps; ...
    H_ps', H_ss];
end