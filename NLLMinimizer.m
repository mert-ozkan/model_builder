classdef NLLMinimizer < matlab.mixin.Copyable
    % NLLMinimizer defines the workflow for NLL optimization.
    % It ensures the inner_model is synchronized with the optimizer's parameters
    % and weights, but delegates specific math to concrete subclasses.

    properties
        inner_model % ModelBuilder % The model to be fitted (ModelBuilder)
        useGPU (1,1) logical = false
        distribution (1,1) string {mustBeMember(distribution, ["normal", "gauss", "gaussian", "gamma"])} = "gaussian"
    end

    properties (Dependent)

        P % all params [modelP, hyperP]
        N % nuisance param(s) from the minimizer (sigma for gauss, kappa for gamma)
        
        n_nuisance
        n_param

        nuisance_parameters
        parameters

        X
        Y
        W
        YHat

        X_
        Y_
        W_
        P_
        YHat_

        aic
        bic
        r2

    end
    
    properties (Access = private)

        dlib_ % distribution library

    end

    properties (Access = protected)

        N_        

    end

    properties (Access = protected)

        nuisance_parameters_ sym = sym('sigma')

    end

    methods
        function self = NLLMinimizer(model_instance, pv)
            % The constructor takes an instance of a ModelBuilder class.
            arguments
                model_instance (1,1)
                pv.useGPU (1,1) logical = false
                pv.distribution (1,1) string = "gaussian"
            end
            self.distribution = pv.distribution;
            self.inner_model = model_instance;
            self.useGPU = pv.useGPU;

        end

        function p0 = estimate(self, x_data, y_data, varargin)
            % Template method for estimating initial parameters.

            if nargin > 1
                if isstring(x_data) || ischar(x_data)
                    varargin = [{x_data, y_data}, varargin];
                    x_data = self.inner_model.X;
                    y_data = self.inner_model.Y;
                end
            else
                x_data = self.inner_model.X;
                y_data = self.inner_model.Y;
            end

            % 1. Estimate Model Parameters
            p_inner_est = self.inner_model.estimate(x_data, y_data, varargin{:});

            % 2. Calculate Residuals
            y_hat = self.inner_model.predict(p_inner_est, X = x_data);
            w = self.inner_model.W;

            % 3. Estimate Nuisance Parameter (Delegated)
            nuisance_est = self.dlib_.estimate_nuisance_parameter(y_data, y_hat, w);

            % 4. Combine
            p0 = [p_inner_est, nuisance_est];
        end

        function varargout = objective_function(self, p, W)
            % The main entry point for the optimizer.
            arguments
                self
                p (1,:)
                W (:,:) = self.inner_model.W_
            end

            % 1. Update Weights if provided and different
            if numel(self.inner_model.W) ~= numel(W) || any(self.inner_model.W_ ~= W, "all")
                self.inner_model.set(W = W);
            end

            % 2. Push parameters to inner model (updates J, YHat, etc.)
            self.inner_model.set(P=p, recompute=true);

            varargout = cell(1,nargout);
            % 3. Calculate NLL
            try
            varargout{1} = self.dlib_.calculate_nll(p, ...
                Y = self.inner_model.Y_(:), ...
                YHat = self.inner_model.YHat_(:), ...
                W = self.inner_model.W_(:));

            catch e
                e
            end
            
            % 4. Calculate Gradient
            if nargout > 1
                varargout{2} = self.dlib_.calculate_gradient(p, ...
                    J = self.inner_model.J_, ...
                    Y = self.inner_model.Y_(:), ...
                    YHat = self.inner_model.YHat_(:), ...
                    W = self.inner_model.W_(:));
            end

            % 5. Calculate Hessian
            if nargout > 2
                varargout{3} = self.dlib_.calculate_hessian(p, ...
                    J = self.inner_model.J_, ...
                    Y = self.inner_model.Y_(:), ...
                    YHat = self.inner_model.YHat_(:), ...
                    W = self.inner_model.W_(:),...
                    H_tensor = self.inner_model.H_tensor_);
            end

            % must output double
            [varargout{:}] = self.convertIfGPU_(varargout{:}, toGPU = false);

        end

        function [lb, ub] = estimate_parameter_bounds(self)
            mdl = self.inner_model;
            lb_inner = []; ub_inner = [];

            if ~isempty(mdl.lower_bounds), lb_inner = mdl.lower_bounds; end
            if ~isempty(mdl.upper_bounds), ub_inner = mdl.upper_bounds; end

            [lb_nuisance, ub_nuisance] = self.dlib_.get_nuisance_bounds(mdl.Y);

            lb = [lb_inner, lb_nuisance];
            ub = [ub_inner, ub_nuisance];
        end
    end

    % --------------------------
    % -----Get/Set Methods------
    % --------------------------

    methods

        function set.useGPU(self,val)

            arguments
                self
                val (1,1) logical
            end         
            if self.useGPU ~= val
                self.useGPU = val;
            end
            self.set_gpu_(val);

        end

        function set.distribution(self,val)

            arguments
                self
                val (1,1) string
            end            
            
            if self.distribution ~= val
                self.distribution = val;
                % assign namespace functions
                self.import_dlib_();                
            end


        end

        function p = get.nuisance_parameters(self)

            p = self.nuisance_parameters_;

        end

        function p = get.N(self)

            p = self.N_;

        end

        function set.N(self, val)

            assert(all(size(val) == size(self.nuisance_parameters)),...
                "Hyperparameters were attempted to an array of incompatible size.");

            self.N_ = val;

        end

        function p = get.P(self)

            p = [self.inner_model.P, self.N];

        end

        function p = get.n_nuisance(self)

            p = numel(self.nuisance_parameters);

        end

        function p = get.n_param(self)

            p = self.inner_model.n_param + self.n_nuisance;

        end

        function p = get.parameters(self)

            p = [self.inner_model.parameters, self.nuisance_parameters];
        end
        

    end

    methods (Access = protected)
        function set_parameters(self, p)

            arguments
                self
                p (1,:)
            end
            % Helper function to distribute the composite parameter vector 'p'
            % to the inner model and this class's properties.
            n_inner_params = self.inner_model.n_param;

            if numel(p) ~= self.n_param
                error('Incorrect number of parameters. Expected %d.', n_inner_params + 1);
            end

            % This assignment triggers the on-demand computation engine
            % within the inner_model if the parameters have changed.
            self.inner_model.P = p(1:n_inner_params);
            self.N = p((n_inner_params+1):end);
        end

        function varargout = convertIfGPU_(self, varargin)

            varargout = cell(1,nargout);
            [varargout{:}] = self.inner_model.convertIfGPU_(varargin{:});

        end

        function set_gpu_(self, val)
            
            if val && ~canUseGPU
                warning("No available GPUs on the machine!!");
                return;
            end            

            if self.useGPU ~= self.inner_model.useGPU
                self.inner_model.useGPU = self.useGPU;
            end

        end
    end

    methods (Access = private)

        function import_dlib_(self)

            % Imports the utility functions as property according to the
            % distribution

            switch self.distribution

                case {'gauss', 'gaussian', 'normal'}

                    ns = 'gausserr';
                    self.nuisance_parameters_ = sym('sigma');

                case 'gamma'

                    ns = 'gammaerr';
                    self.nuisance_parameters_ = sym('kappa');

            end

            func_strs = {'estimate_nuisance_parameter',...
                'get_nuisance_bounds',...
                'calculate_nll',...
                'calculate_gradient',...
                'calculate_hessian'};

            for funcN = func_strs(:)'
                self.dlib_.(funcN{:}) = str2func(sprintf('%s.%s',ns,funcN{:}));
            end

        end


    end

end