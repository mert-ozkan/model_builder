classdef GammaNLLMinimizer < NLLMinimizer
    % GammaNLLMinimizer delegates math to the +gammaerr package.
    properties (Access = protected)
        hyper_parameters_
    end
    
    methods
        function self = GammaNLLMinimizer(model_instance)
            self@NLLMinimizer(model_instance);
            % Assign the specific hyperparameter symbol for this distribution
            self.hyper_parameters_ = sym('k');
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
            % Estimate k based on weighted relative variance
            % YHat = self.Model.YHat;
            % R = self.Model.R;
            % W = self.Model.W;
            
            valid = YHat > 0;
            if ~any(valid), val = 1; return; end
            R = Y - YHat;
            
            % Relative Squared Error
            rel_sq_err = (R(valid) ./ YHat(valid)).^2;
            
            % Weighted mean of relative variance
            val = 1 / mean(rel_sq_err .* W(valid), 'all'); 
        end
        
        function [lb, ub] = get_nuisance_bounds(~,~)
            lb = 1e-6; ub = Inf; 
        end
        
        function nll = calculate_nll(self, p)
            Y = self.Model.Y(:);
            YHat = self.Model.YHat(:);
            W = self.Model.W(:);
            
            nll = gammaerr.calculate_nll(p, Y=Y, YHat=YHat, W=W);
        end
        
        function G = calculate_gradient(self, p)
            J = self.Model.J;
            Y = self.Model.Y(:);
            YHat = self.Model.YHat(:);
            W = self.Model.W(:);
            
            if isempty(J), G = []; return; end
            
            G = gammaerr.calculate_gradient(p, J=J, Y=Y, YHat=YHat, W=W);
        end
        
        function H = calculate_hessian(self, p)
            J = self.Model.J;
            Y = self.Model.Y(:);
            YHat = self.Model.YHat(:);
            W = self.Model.W(:);
            H_tensor = self.Model.H_tensor;
            
            if isempty(J), H = []; return; end
            
            H = gammaerr.calculate_hessian(p, J=J, Y=Y, YHat=YHat, W=W, H_tensor=H_tensor);
        end
    end
end