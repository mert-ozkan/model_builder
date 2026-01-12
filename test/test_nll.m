% Clear workspace
clear; clc; close all;

% --- Simulation Settings ---
true_params = [10, 0.8, 2]; % a=10, b=0.8, c=2
x_data = (1:0.2:10)';
n_points = numel(x_data);

% Instantiate Model
mdl = PowerLawModel();
mdl.mute();

% Define scenarios
gaussian_sigmas = [0.1, 0.5, 1.0];
gamma_shapes    = [100, 20, 5]; % High shape = low noise (CV = 1/sqrt(k))

fprintf('=================================================================\n');
fprintf('TESTING GAUSSIAN NLL MINIMIZER (Additive Noise)\n');
fprintf('True Params: a=%.2f, b=%.2f, c=%.2f\n', true_params);
fprintf('=================================================================\n');

% --- GAUSSIAN LOOP ---
for sigma = gaussian_sigmas
    fprintf('\n--- Noise Level: Sigma = %.2f ---\n', sigma);
    
    % 1. Simulate Data
    y_clean = mdl.simulate(true_params, 0, x_data); % Sigma=0 for clean
    y_obs = y_clean + randn(n_points, 1) * sigma;
    
    % 2. Setup Minimizer
    mdl.X = x_data;
    mdl.Y = y_obs;
    fitter = GaussianNLLMinimizer(mdl);
    
    % 3. Initial Guess
    p0 = fitter.estimate(x_data, y_obs);
    fprintf('Initial Guess: [a=%.2f, b=%.2f, c=%.2f, sigma=%.2f]\n', p0);
    
    % 4. Optimization
    % Note: p includes [model_params, sigma]
    obj_fun = @(p) fitter.objective_function(p, mdl.W);
    
    options = optimoptions('fminunc', ...
        'Algorithm', 'trust-region', ...
        'SpecifyObjectiveGradient', true, ...
        'HessianFcn', 'objective', ...
        'Display', 'off');
        
    [p_hat, nll_val, exitflag, output] = fminunc(obj_fun, p0, options);
    
    % 5. Results & Uncertainty
    % Covariance = inv(Hessian)
    [~, ~, H] = fitter.objective_function(p_hat, mdl.W);
    cov_matrix = inv(H);
    std_err = sqrt(diag(cov_matrix))';
    
    % 6. Report
    fprintf('Fitted Params: a=%.3f, b=%.3f, c=%.3f, sigma=%.3f\n', p_hat);
    fprintf('Std Errors:    a=%.3f, b=%.3f, c=%.3f, sigma=%.3f\n', std_err);
    fprintf('Final NLL: %.4f | Exit Flag: %d | Iterations: %d\n', ...
        nll_val, exitflag, output.iterations);
end


fprintf('\n\n=================================================================\n');
fprintf('TESTING GAMMA NLL MINIMIZER (Multiplicative Noise)\n');
fprintf('True Params: a=%.2f, b=%.2f, c=%.2f\n', true_params);
fprintf('=================================================================\n');

%% --- GAMMA LOOP ---
for k = gamma_shapes
    fprintf('\n--- Noise Level: Shape (k) = %.1f (CV ≈ %.1f%%) ---\n', k, 100/sqrt(k));
    
    % 1. Simulate Data
    % Gamma Mean = y_clean, Variance = y_clean^2 / k
    % MATLAB gamrnd(A,B) -> Mean=AB, Var=AB^2
    % Let A = k, B = y_clean / k
    y_clean = mdl.simulate(true_params, 0, x_data);
    y_obs = gamrnd(k, y_clean ./ k);
    
    % 2. Setup Minimizer
    mdl.X = x_data;
    mdl.Y = y_obs;
    fitter = GammaNLLMinimizer(mdl);
    
    % 3. Initial Guess
    p0 = fitter.estimate(x_data, y_obs);
    fprintf('Initial Guess: [a=%.2f, b=%.2f, c=%.2f, k=%.2f]\n', p0);
    
    % 4. Optimization
    obj_fun = @(p) fitter.objective_function(p, mdl.W);
    
    % Gamma optimization can be tricky if params go negative. 
    % NLL returns Inf, but fminunc 'trust-region' requires gradient defined everywhere 
    % visited. Often better to use fmincon for bounds, but we will try fminunc
    % with a tight tolerance.
    options = optimoptions('fminunc', ...
        'Algorithm', 'trust-region', ...
        'SpecifyObjectiveGradient', true, ...
        'HessianFcn', 'objective', ...
        'Display', 'off', ...
        'MaxFunctionEvaluations', 1000);
        
    try
        [p_hat, nll_val, exitflag, output] = fminunc(obj_fun, p0, options);
        
        % 5. Results & Uncertainty
        [~, ~, H] = fitter.objective_function(p_hat, mdl.W);
        cov_matrix = inv(H);
        std_err = sqrt(diag(cov_matrix))';
        
        % 6. Report
        fprintf('Fitted Params: a=%.3f, b=%.3f, c=%.3f, k=%.1f\n', p_hat);
        fprintf('Std Errors:    a=%.3f, b=%.3f, c=%.3f, k=%.1f\n', std_err);
        fprintf('Final NLL: %.4f | Exit Flag: %d | Iterations: %d\n', ...
            nll_val, exitflag, output.iterations);
            
    catch ME
        fprintf('Optimization failed: %s\n', ME.message);
    end
end