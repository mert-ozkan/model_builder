% Clear workspace
clear; clc; close all;

% --- Simulation Settings ---
true_params = [10, 0.8, 2]; % a=10, b=0.8, c=2
x_data = (1:0.2:10)';
n_points = numel(x_data);


% Define scenarios
n_lvl = 10;
gaussian_sigmas = linspace(.1,4, n_lvl);
gamma_shapes    = logspace(2, .1, n_lvl);%[100, 20, 5]; % High shape = low noise (CV = 1/sqrt(k))

fprintf('=================================================================\n');
fprintf('TESTING GAUSSIAN NLL MINIMIZER (Additive Noise)\n');
fprintf('True Params: a=%.2f, b=%.2f, c=%.2f\n', true_params);
fprintf('=================================================================\n');


% --- GAUSSIAN LOOP ---
[p_gauss, se_gauss, iter_gauss] = deal(cell(1, n_lvl));
for ii = 1:n_lvl
    sigma = gaussian_sigmas(ii);
    fprintf('\n--- Noise Level: Sigma = %.2f ---\n', sigma);
    
    % Instantiate Model
    mdl = PowerLawModel(useGPU=true);
    mdl.mute();
    % 1. Simulate Data
    y_obs = mdl.simulate(true_params, sigma, x_data); % Sigma=0 for clean
    
    % 2. Setup Minimizer
    % mdl.X = x_data;
    % mdl.Y = y_obs;
    mdl.set(X = x_data, Y = y_obs);
    fitter = NLLMinimizer(mdl, distribution='gamma', useGPU=true);
    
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

    p_gauss{ii} = p_hat;
    se_gauss{ii} = std_err;
    iter_gauss{ii} = output.iterations;
end

%% --- GAMMA LOOP ---
fprintf('\n\n=================================================================\n');
fprintf('TESTING GAMMA NLL MINIMIZER (Multiplicative Noise)\n');
fprintf('True Params: a=%.2f, b=%.2f, c=%.2f\n', true_params);
fprintf('=================================================================\n');

[p_gamma, se_gamma, iter_gamma] = deal(cell(1, n_lvl));
for ii = 1:n_lvl
    
    k = gamma_shapes(ii);
    fprintf('\n--- Noise Level: Shape (k) = %.1f (CV ≈ %.1f%%) ---\n', k, 100/sqrt(k));
    
    % Instantiate Model
    mdl = PowerLawModel();
    mdl.mute();
    % 1. Simulate Data
    % Gamma Mean = y_clean, Variance = y_clean^2 / k
    % MATLAB gamrnd(A,B) -> Mean=AB, Var=AB^2
    % Let A = k, B = y_clean / k
    y_obs = mdl.simulate(true_params, k, x_data, 'gamma');
    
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

        p_gamma{ii} = p_hat;
        se_gamma{ii} = std_err;
        iter_gamma{ii} = output.iterations;
            
    catch ME
        fprintf('Optimization failed: %s\n', ME.message);
    end
end

%% Plot

cat_est = @(x,y) cat(3,cat(1,x{:}), cat(1,y{:}));
p_est = cat_est(p_gauss,p_gamma);
se_est = cat_est(se_gauss,se_gamma);
iter_est = cat_est(iter_gauss,iter_gamma);
k_est = [gaussian_sigmas; gamma_shapes]';

n_param = size(p_est,2);
tiles = tiledlayout(2,n_param,Padding='compact');
for ii = 1:n_param

    if ii < n_param
        x = squeeze(p_est(:,ii,:))./true_params(ii);        
    else
        x = squeeze(p_est(:,ii,:)) ./ k_est;
    end

    err = squeeze(se_est(:,ii,:));
    nexttile(tilenum(tiles,1,ii))
    lims = do.range(x(:));
    % errorbar(gaussian_sigmas,x(:,1), err(:,1));
    plot(gaussian_sigmas,x(:,1));
    ylim(lims);
    nexttile(tilenum(tiles,2,ii))
    % errorbar(gamma_shapes,x(:,2),err(:,2));
    plot(gamma_shapes,x(:,2));
    ylim(lims);
    xscale('log')
    set(gca, 'XDir', 'reverse')
    % scatter(gamma_shapes, x(:,2));
    

end

