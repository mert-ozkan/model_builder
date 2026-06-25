function [lb, ub] = get_nuisance_bounds(Y)
lb = 0; ub = std(Y(:)) * 10; % Relaxed upper bound
end