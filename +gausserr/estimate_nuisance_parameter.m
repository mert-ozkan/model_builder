function val = estimate_nuisance_parameter(Y, YHat, W)
% Estimate nuisance parameter for gaussian dist
arguments

    Y
    YHat
    W = 1

end

% Estimate sigma from Weighted Residuals (wR)
wR = W .* (Y-YHat);
val = std(wR, 0, 'all');

end