classdef OmniPS < ModelBuilder
    % PowerLawModel implements y = a * x^(-b) + c
    
    properties (SetAccess = protected)
        % Abstract property implementation
        formula 
        x 
        y 
        y_hat 
    end
    
    properties (Dependent)
        % Validation is inherited from ModelBuilder abstract properties
        parameters 
        lower_bounds
        upper_bounds
    end
    
    properties (Access = protected)
        lower_bounds_ = []
        upper_bounds_ = []
    end
    
    methods
        function self = OmniPS(pv)

            arguments

                pv.n_harmonic_component = 0
                pv.max_harmonic = 10
                pv.n_single_component = 2

            end
            % Initialize symbolic variables
            self.x = sym('x');
            self.y = sym('y');
            
            % Define parameters
            % aperiodic
            intercept = sym('beta');
            slopes = sym('g',[1,3]);
            transition = sym('s', [1,2]);
            knees =  sym('knee', [1,2]);
            ap_fml = intercept * self.x.^slopes(1) ...
                * (1 + (self.x/knees(1)).^transition(1)).^((slopes(2) - slopes(1)) / transition(1))...
                * (1 + (self.x/knees(2)).^transition(2)).^((slopes(3) - slopes(2)) / transition(2));

            
            % periodic
            % single peaks
            n_single = pv.n_single_component;
            amp = sym('a', [1, n_single]);
            cent = sym('c', [1, n_single]);
            bw = sym('sigma', [1, n_single]);
            p_single_fml = prod(amp .^ exp(-((self.x - cent) ./ (bw .* sqrt(2))).^2));

            % harmonic component
            n_harm_comp = pv.n_harmonic_component;
            max_harm = pv.max_harmonic;
            if n_harm_comp
                amp_harm = sym('a', [max_harm, n_harm_comp]);
                cent_harm = sym('c', [1, n_harm_comp]);
                cent_harm = (1:max_harm)' * cent_harm;
                bw_harm = sym('sigma', [1, 1]);
                p_harm_fml = amp_harm .^ exp(-((self.x - cent_harm) ./ (bw_harm .* sqrt(2))).^2);
                p_harm_fml = prod(p_harm_fml(:));

            else

                p_harm_fml = 1;

            end

            self.formula = ap_fml * p_single_fml * p_harm_fml;           
            
            % Pre-calculate y_hat symbolic expression (required by Abstract class)
            self.y_hat = self.formula;
            
        end
        
        function p = get.parameters(self)
            % Order: [a, b, c]
            p = [sym('a'), sym('b'), sym('c')];
        end
        
        % --- Bounds Getters/Setters ---
        
        function b = get.lower_bounds(self)
            if ~isempty(self.lower_bounds_)
                b = self.lower_bounds_;
            elseif isempty(self.Y) || isempty(self.X)
                b = [];
            else
                % Default Lower Bounds: [a, b, c]
                % a > 0, b (power) usually > -5, c > 0
                b = [1e-9, -5, 0];
                
                % Cache the calculated bounds
                self.lower_bounds_ = b;
            end
        end
        
        function set.lower_bounds(self, val)
            self.lower_bounds_ = val;
        end
        
        function b = get.upper_bounds(self)
            if ~isempty(self.upper_bounds_)
                b = self.upper_bounds_;
            elseif isempty(self.Y) || isempty(self.X)
                b = [];
            else
                % Default Upper Bounds
                % a: proportional to max Y
                % b: power usually < 10
                % c: max Y
                max_y = max(self.Y(:));
                b = [max_y * 100, 10, max_y];
                
                % Cache the calculated bounds
                self.upper_bounds_ = b;
            end
        end
        
        function set.upper_bounds(self, val)
            self.upper_bounds_ = val;
        end
        
        % --- Estimation ---
        
        function p_est = estimate(self, x_data, y_data, ~)
            % ESTIMATE provides an initial guess for [a, b, c].
            x_data = x_data(:);
            y_data = y_data(:);
            
            c_candidates = linspace(0, min(y_data)*0.99, 10);
            best_mse = Inf;
            p_est = [1, 1, 0]; 
            
            for c_guess = c_candidates
                y_shifted = y_data - c_guess;
                if any(y_shifted <= 0), continue; end
                
                % Linear fit in log-log space
                coeffs = polyfit(log(x_data), log(y_shifted), 1);
                b_est = -coeffs(1);
                a_est = exp(coeffs(2));
                
                y_pred = a_est .* (x_data .^ -b_est) + c_guess;
                mse = mean((y_data - y_pred).^2);
                
                if mse < best_mse
                    best_mse = mse;
                    p_est = [a_est, b_est, c_guess];
                end
            end
        end
    end
end