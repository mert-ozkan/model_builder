function val = estimate_nuisance_parameter(Y, YHat, W)

% Estimate nuisance parameter for gamma dist
arguments

    Y
    YHat
    W = 1

end
% Estimate k based on weighted relative variance

valid = YHat > 0;
if ~any(valid), val = 1; return; end
R = Y - YHat;

% Relative Squared Error
rel_sq_err = (R ./ YHat).^2;

% Weighted mean of relative variance
val = 1 / mean(rel_sq_err .* W, 'all');
end