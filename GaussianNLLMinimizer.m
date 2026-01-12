classdef GaussianNLLMinimizer < NLLMinimizer
    % GaussianNLLMinimizer
    properties (Access = protected)
        hyper_parameters_ 
    end
    
    methods
        function self = GaussianNLLMinimizer(model_instance)
            self@NLLMinimizer(model_instance);
            % Assign the specific hyperparameter symbol for this distribution
            self.hyper_parameters_ = sym('sigma');
        end
    end
    
    methods (Access = protected)
        function val = estimate_nuisance_parameter(self, Y, YHat, W)

            arguments

                self
                Y = self.Model.Y
                YHat = self.Model.YHat
                W = self.Model.W

            end
            % Estimate sigma from Weighted Residuals (wR)
            wR = W .* (Y-YHat);
            val = std(wR, 0, 'all');
        end
        
        function [lb, ub] = get_nuisance_bounds(~, Y)
            lb = 0; ub = std(Y(:)) * 10; % Relaxed upper bound
        end
        
        function nll = calculate_nll(self, p)
            % We pass raw R and W to handle the math explicitly
            R = self.Model.R; 
            W = self.Model.W;
            nll = gausserr.calculate_nll(p, R=R, W=W);
        end
        
        function G = calculate_gradient(self, p)
            J = self.Model.J;
            R = self.Model.R; 
            W = self.Model.W;
            
            if isempty(J), G = []; return; end
            
            G = gausserr.calculate_gradient(p, J=J, R=R, W=W);
        end
        
        function H = calculate_hessian(self, p)
            J = self.Model.J;
            R = self.Model.R;
            W = self.Model.W;
            H_tensor = self.Model.H_tensor;
            
            if isempty(J), H = []; return; end
            
            H = gausserr.calculate_hessian(p, J=J, R=R, W=W, H_tensor=H_tensor);
        end
    end
end