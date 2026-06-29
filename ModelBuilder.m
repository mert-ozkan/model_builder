classdef ModelBuilder < matlab.mixin.Copyable
    % ModelBuilder is a class that provides a framework for
    % building, fitting, and evaluating symbolic mathematical models.
    % It implements a "compute-on-demand" pattern, where numerical results
    % are calculated only when first requested. Changing core properties
    % automatically invalidates previous calculations.

    properties (SetAccess = protected, SetObservable)
        formula sym % The main symbolic function for the model
    end

    properties (Dependent)
        lower_bounds (1,:) double % Lower bounds for parameters
        upper_bounds (1,:) double % Upper bounds for parameters
        lb (1,:) % lower
        ub (1,:) % upper parameter bound        
    end
  
    properties
        verbose (1,1) logical = true % Controls whether status messages are displayed
        useGPU (1,1) logical = false
        cache (1,1) logical = false % cache the model for better memory use
        x sym = sym('x')    % The symbolic independent variable (e.g., 'x')
        y sym = sym('y')    % The symbolic dependent variable (e.g., 'y')
        y_hat = sym('y_hat') % Symbolic representation of the model's prediction
    end

    properties (SetAccess = protected)
        % --- Hidden Storage Properties ---
        W_ (:, :) {mustBeLessThanOrEqual(W_, 1), mustBeGreaterThanOrEqual(W_, 0)} = 1
        P_ (1, :) = []
        X_ (:, 1) = []
        Y_ (:, :) = []

        jacobian_ sym = sym.empty()
        hessian_ sym = sym.empty()

        YHat_ (:, 1) = []
        J_ (:,:) = []
        H_tensor_ (:,:,:) = []
        G_ (:,1) = []

        licX (:,:) double = [] % linear inequality constraints, relationship mat, n_param x n_param
        licY (:,1) double = [] % licX * P <= licY
        lecX (:,:) double = [] % linear equality constraint, relationship mat
        lecY (:,1) double = [] % lecX * P == lecY

    end

    properties (Dependent, SetAccess=protected)
        parameters 

        % --- Public-Facing Properties with On-Demand Computation ---
        X, Y % x_data, y_data
        W, P % weights, parameters
        jacobian, hessian
        YHat, J, H_tensor % y_hat, jacobian matrix, hessian matrrix before summation
        G % gradient

        % --- Other Derived Properties ---
        n_param
        n_sample 
        n_observation
        data_size
        H, R, wR, SSR % hessian matrix, residuals, weighted residuals, ssr
        R_, wR_
        null_model
        NULL_
    end

    % Cached Functions from Symbolic Expressions
    properties (Access = protected)

        model_func_ function_handle
        jacobian_func_ function_handle
        hessian_func_ function_handle
        null_vec_ = sym('null') % to preserve the shape of hessian and jacobian tensors
        data_size_ double {mustBeInteger, mustBePositive}
        n_param_ double {mustBeInteger, mustBePositive}
        lb_
        ub_
        
    end

    properties (Constant, Access = protected)

        data_order_ = {'X', 'Y', 'P', 'YHat', 'W', 'G', 'J', 'H_tensor'}

    end

    %======================================================================
    % INIT METHODS
    %======================================================================
    methods

        function self = ModelBuilder(fml, pv)

            arguments

                fml sym = []
                
                pv.cache (1,1) logical = false
                pv.useGPU (1,1) logical = false
                pv.verbose (1,1) logical = false
                pv.data_size {mustBeInteger, mustBePositive} % size of Y matrix
                pv.n_param {mustBeInteger, mustBePositive}

            end

            assert(~isfield(pv, 'n_param') || isempty(fml), 'Either set n_param or model formula, NOT BOTH!')

            self.useGPU = pv.useGPU;
            self.cache = pv.cache;
            self.verbose = pv.verbose;
            
            if isfield(pv, 'data_size')
                self.data_size_ = pv.data_size;
            end

            if isfield(pv, 'n_param')
                self.n_param_ = pv.n_param;
            end

            % Add listener to solve subclass model after initiation
            addlistener(self, 'formula', 'PostSet', @self.solve);

            if ~isempty(fml)

                self.formula = fml;

            end

        end

    end
    %======================================================================
    % SET/GET METHODS: CORE DATA
    %======================================================================
    methods
        function set.W(self, value)
            
            if isempty(value), value = 1; end
            if isscalar(value), value = ones(self.n_sample,1)*value; end
            self.W_ = self.convertIfGPU_(value);

        end

        function val = get.W(self)
            val = self.convertIfGPU_(self.W_, toGPU=false);
        end

        function set.P(self, value)
            if isempty(value) && ~isempty(self.n_param_)
                value = nan(1,self.n_param_);
            end
            self.P_ = self.convertIfGPU_(value);
        end

        function val = get.P(self)
            val = self.convertIfGPU_(self.P_, toGPU=false);
        end

        function set.X(self, value)
            if isempty(value) && ~isempty(self.n_sample_)
                value = nan(self.n_sample_,1);
            end
            self.X_ = self.convertIfGPU_(value);
        end

        function val = get.X(self)
            val = self.convertIfGPU_(self.X_, toGPU=false);
        end

        function set.Y(self, value)
            if isempty(value) && ~isempty(self.data_size_)
                value = nan(self.data_size_);
            end
            self.Y_ = self.convertIfGPU_(value);
        end

        function val = get.Y(self)
            val = self.convertIfGPU_(self.Y_, toGPU=false);
        end        

    end

    %======================================================================
    % GET METHODS: SYMBOLIC & COMPUTED PROPERTIES
    %======================================================================
    methods
        % --- Symbolically Computed Properties ---
        function p = get.parameters(self)
            % Order: [a, b, c]
            p = setdiff(symvar(self.formula), [self.x, self.y, self.y_hat]);

        end

        function val = get.jacobian(self)
            if isempty(self.jacobian_)
                self.solve_jacobian();
            end
            val = self.jacobian_;
            hasNull = has(val, self.null_vec_);
            if any(hasNull)
                val(hasNull) = val(hasNull) - self.null_vec_;
            end
        end

        function val = get.hessian(self)
            if isempty(self.hessian_)
                self.solve_hessian();
            end
            val = self.hessian_;
            hasNull = has(val, self.null_vec_);
            if any(hasNull)
                val(hasNull) = val(hasNull) - self.null_vec_;
            end
        end

        % --- Numerically Computed Properties ---
        function val = get.YHat(self)
            if isempty(self.YHat_) || all(isnan(self.YHat_))
                self.YHat = self.predict();
            end
            % convert to cpu if useGPU
            val = self.convertIfGPU_(self.YHat_, toGPU=false);
        end

        function set.YHat(self, value)
            if isempty(value) && ~isempty(self.data_size_)
                value = nan(self.data_size_);
            end
            % convert to cpu if useGPU
            self.YHat_ = self.convertIfGPU_(value, toGPU=false);
        end

        function val = get.J(self)
            if isempty(self.J_)
                self.compute_jacobian();
            end
            val = self.convertIfGPU_(self.J_, toGPU=false);
        end

        function set.J(self, value)
            if isempty(value) && ~isempty(self.data_size_) && ~isempty(self.n_param_)
                value = nan(self.data_size_(1), self.n_param_);
            end
            % convert to cpu if useGPU
            self.J_ = self.convertIfGPU_(value);
        end

        function val = get.G(self)
            if isempty(self.G_)
                self.compute_gradient();
            end
            val = self.convertIfGPU_(self.G_, toGPU=false);
        end

        function set.G(self, value)
            if isempty(value) && ~isempty(self.data_size_) && ~isempty(self.n_param_)
                value = nan(self.data_size_(1), self.n_param_);
            end
            % convert to cpu if useGPU
            self.G_ = self.convertIfGPU_(value);
        end

        function val = get.H_tensor(self)
            if isempty(self.H_tensor_)
                self.compute_hessian();
            end
            val = self.convertIfGPU_(self.H_tensor_, toGPU=false);
        end

        function set.H_tensor(self, value)
            if isempty(value) && ~isempty(self.data_size_) && ~isempty(self.n_param_)
                value = nan(self.data_size_(1), self.n_param_, self.n_param_);
            end
            % convert to cpu if useGPU
            self.H_tensor_ = self.convertIfGPU_(value);
        end

        function mdl = get.null_model(self)

            % either the noise or the intercept (mean) model
            y_data = self.Y;
            if isempty(self.Y), mdl = struct(); return; end
            if ~isempty(self.W_)
                y_data = y_data.*self.W_;
            end

            avg = mean(y_data(:));
            n_params0 = abs(avg) >= eps; % i.e., 0 if avg = 0, else 1
            aic0 = calculate_aic_(y_data(:), n_params0);
            if n_params0
                fit0 = avg;
                type0 = 'intercept';
            else
                fit0 = [];
                type0 = 'noise';
            end

            mdl = struct(type = type0, ...
                P = self.convertIfGPU_(fit0, toGPU = false), ...
                aic = self.convertIfGPU_(aic0,toGPU=false));

        end

        function set.useGPU(self, val)

            arguments
                self
                val (1,1) logical
            end

            if self.useGPU ~= val

                self.useGPU = val;
                % must re-store values to convert to or from gpuArrays
                data_args =  {'X', 'Y', 'P', 'W'};
                n_args = numel(data_args);
                args = {};
                for ii =1:n_args

                    argN = data_args{ii};
                    valN = self.(argN);
                    if ~isempty(valN)
                        args{end+1} = argN;
                        args{end+1} = valN;
                    end
                end
                self.set(args{:}, recompute = true);

            end

        end

        function set.data_size_(self, val)

            if isscalar(val), val = [val, 1]; end
            self.data_size_ = val;

        end

    end

    %======================================================================
    % GET METHODS: OTHER DERIVED PROPERTIES
    %======================================================================
    methods
        function n = get.n_sample(self)
            if ~isempty(self.data_size_)
                n = self.data_size_(1);
            else
                n = size(self.X_, 1);  % check what to do when using weights
            end
        end

        function n = get.data_size(self)

            if ~isempty(self.data_size_)
                n = self.data_size_;
            else
                n = numel(self.Y_);
            end

        end

        function n = get.n_param(self)

            if ~isempty(self.n_param_)
                n = self.n_param_;
            else
                n = numel(self.parameters);
            end

        end

        function n = get.n_observation(self)
            
            if ~isempty(self.data_size_)
                n = self.data_size_(2);
            else
                n = size(self.Y_, 2);  % check what to do when using weights
            end

        end

        function R = get.R(self)
            R = self.convertIfGPU_(self.R_, toGPU=false);
        end

        function R = get.R_(self)

            R =  self.Y_ - self.YHat_;

        end

        function R = get.wR(self)
            R = self.convertIfGPU_(self.wR_, toGPU=false);
        end

        function R = get.wR_(self)
            
            R = self.W_ .* self.R_;

        end
        function H = get.H(self)
            if isempty(self.H_tensor); H = []; return; end
            H = squeeze(sum(self.H_tensor, 1));
        end

        function SSR = get.SSR(self)
            if isempty(self.R); SSR = NaN; return; end
            SSR = sum(self.wR.^2);
        end

        function n = get.NULL_(self)
            n = self.convertIfGPU_(zeros(size(self.X_)));
        end
    end

    %======================================================================
    % CORE COMPUTATION METHODS
    %======================================================================
    methods

        function set(self, pv)

            % set data properties
            % depending on what property is set, it automatically deletes
            % or recomputes relevant properties
            %
            % if integrity = true, it deletes all associated data and
            % recomputes all dependent data if P, X and Y exist\
            %   else, changes are standalone 
            % 1. Clear Y if X changed,            
            % 2. Reset W=1 if X changed
            % 3. Recompute YHat if X or P changed
            % 4. Recompute J, G, H_tensor if X, Y, P, or W changed            
 
            arguments
                self
                
                pv.X {mustBeNonempty}
                pv.Y {mustBeNonempty}
                pv.P {mustBeNonempty}
                pv.W {mustBeNonempty}

                % pv.lb
                % pv.ub
                pv.integrity (1,1) logical = true
                pv.recompute (1,1) logical = false
            
            end

            assert(~isfield(pv, 'Y') || (isfield(pv, 'X') || ~isempty(self.X_)), ...
                'To set Y, MUST PROVIDE X.');

            assert(~pv.recompute || pv.integrity, ...
                ['Calling `set(...)` or `clear(...)`, `integrity` ' ...
                'must be `true` if `recompute` is `true`!'])

            props = rmfield(pv,{'integrity', 'recompute'});
            
            % set props
            props = self.order_data_props_(props);
            prop_names = fieldnames(props);
            for propN = prop_names(:)'
                self.(propN{:}) = props.(propN{:});
            end    

            % post clean-up
            [props2clear, props2recomp] = self.chain_property_changes_(prop_names{:});

            % clear downstream props
            if pv.integrity
                props2clear = [props2clear, props2recomp];
            else
                props2clear = props2recomp;             
            end
            self.clear(props2clear{:}, integrity=false, recompute = false);

            % only recomp if X, P and Y exist, else clear
            if pv.recompute
                props2recomp = self.order_data_props_(props2recomp);
                self.compute(props2recomp{:});
            end

        end

        function clear(self, props, pv)

            % if integrity = true, it deletes all associated data and
            % recomputes all dependent data if P, X and Y exist

            arguments
                self 
            end

            arguments (Repeating)
                props char {mustBeMember(props, {'X', 'Y', 'W', 'YHat', 'G', 'J', 'H_tensor'})}
            end

            arguments                
            
                pv.integrity (1,1) logical = true
                pv.recompute (1,1) logical = false % force recomputes computed props, if true, it only clears
            
            end

            assert(~pv.recompute || pv.integrity, ...
                ['Calling `set(...)` or `clear(...)`, `integrity` ' ...
                'must be `true` if `recompute` is `true`!'])
            
            % clear and recomp downstream props
            [props2clear, props2recomp] = self.chain_property_changes_(props{:});
            if pv.integrity % do not clear related data if requested not to
                props2clear = [props, props2clear, props2recomp];
            else
                props2clear = [props, props2recomp]; % always clear computed data               
            end   

            props2clear = self.order_data_props_(props2clear);
            for propN = props2clear(:)'
                self.(propN{:}) = [];
            end    

            if pv.recompute
                props2recomp = self.order_data_props_(props2recomp);
                self.compute(props2recomp{:});
            end
            
        end

        function allocate(self,pv)

            arguments
                self
                pv.data_size
                pv.n_param
            end

            if isfield(pv, 'data_size')
                self.data_size_ = pv.data_size;
            end

            if isfield(pv, 'n_param')
                self.n_param_ = pv.n_param;
            end

        end

        function solve(self, ~, ~)

            self.solve_model();
            self.solve_jacobian();
            self.solve_hessian();

        end

        function compute(self, data_prop)
            % Computes specified numerical outputs, or all by default.
            % SYNTAX:
            %   compute(self)              % Computes all outputs
            %   compute(self, 'YHat', 'J') % Computes YHat and Jacobian

            arguments
                self
            end

            arguments (Repeating)
                data_prop string {mustBeMember(data_prop, {'YHat', 'G', 'J', 'H_tensor', 'H'})}
            end

            if isempty(data_prop)
                % Default to all if no specific properties are requested
                toCompute = ["YHat", "G", "J", "H_tensor"];
            else
                toCompute = strings(size(data_prop));
                for i = 1:numel(data_prop)
                    toCompute(i) = validatestring(data_prop{i}, ...
                        {'YHat', 'J', 'G', 'H_tensor'}, 'compute', 'property to compute');
                end
            end

            if self.verbose; fprintf('--- Beginning On-Demand Computation ---\n'); end

            % Use unique to avoid computing the same property twice
            for prop = unique(toCompute, 'stable')
                if self.verbose; fprintf("Requesting '%s'...\n", prop); end
                % Accessing the property will trigger its on-demand get method
                self.(prop);
            end

            if self.verbose; fprintf('--- Computation Complete ---\n'); end
        end

        function YHat = predict(self, P, pv)

            arguments
                self
                P = self.P_
                pv.X = self.X_
            end

            % data
            if self.verbose; fprintf('Computing YHat_...\n'); end
            tStart = tic;

            P = self.convertIfGPU_(P);
            x_data = self.convertIfGPU_(pv.X);

            if isempty(P) || isempty(x_data)
                if ~isempty(self.n_param_) && ~isempty(self.data_size_)
                    value = nan(self.data_size_);
                else
                    value = [];
                end
        		self.YHat_ = self.convertIfGPU_(value); 
                YHat = value;
                if self.verbose; fprintf('\tCannot compute: P or X is empty.\n'); end
                return;

            end
            YHat = self.model_func_(P, x_data);
            YHat = self.convertIfGPU_(YHat, toGPU=false);
            if self.verbose; fprintf('\tDone. Elapsed time is %.4f seconds.\n', toc(tStart)); end
        end

        function y_sim = simulate(self, p, sigma, x_vals, distribution)
            % Simulates data from the model with added Gaussian noise.
            % This method does not alter the state of the object.
            arguments
                self
                p (1,:) double % The parameter values to use for simulation
                sigma (1,1) double % The standard deviation of the noise
                x_vals (:,1) double % The x-values to simulate at
                distribution = 'gaussian' % 'gamma'
            end
            
            % 1. Predict the clean signal using the model's formula
            y_clean = self.predict(p, X = x_vals);
            
            % 2. Generate Gaussian noise with the specified sigma - change
            switch distribution
                case {'gauss', 'gaussian', 'normal'}
                    noise = randn(size(y_clean)) * sigma;
                    % 3. Add the noise to the clean signal
                    y_sim = y_clean + noise;
                case {'gamma'}

                    y_sim = gamrnd(sigma, y_clean./sigma);

            end    
        end
    	function [expr, input_order] = stabilize_expression_(self, expr, addNull)

            arguments
                self
                expr
                addNull = false
            end
            % if expr is a matrix and it contains x in some elements
            % but not all, null_vec_ must be added to the terms to ensure
            % shape of the ouput later is consistent
            input_order = {self.parameters, self.x};
            hasX = has(expr, self.x);
            if addNull && ~all(hasX(:))

                expr(~hasX) = expr(~hasX) + self.null_vec_;
                input_order = [input_order,{self.null_vec_}];

            end

        end

        function solve_model(self)

            self.model_func_ = self.expr2func_(self.formula, ...
                {self.parameters, self.x});

        end	

        function solve_jacobian(self)
            if self.verbose
                fprintf('Solving symbolic jacobian_...\n');
            end
            tStart = tic;
            j = self.solve_jacobian_(self.formula, self.parameters);
            [self.jacobian_, input_order] = self.stabilize_expression_(j, ...
                true);% last argument is addNull
            % Create matlab function
            self.jacobian_func_ = self.expr2func_(self.jacobian_, ...
                input_order);
            if self.verbose; fprintf('\tDone. Elapsed time is %.4f seconds.\n', toc(tStart)); end
        end

        function compute_jacobian(self)

            if self.verbose; fprintf('Computing J_...\n'); end
            tStart = tic;
            if isempty(self.X_) || isempty(self.P_)

                self.J = [];
                if self.verbose; fprintf('\tCannot compute: P or X is empty.\n'); end
                return;
            end
            inputs = {self.P_, self.X_};
            if nargin(self.jacobian_func_) == 3
                inputs = [inputs, self.NULL_];
            end
            self.J = self.jacobian_func_(inputs{:});
            if self.verbose; fprintf('\tDone. Elapsed time is %.4f seconds.\n', toc(tStart)); end
        end

        function compute_gradient(self)
            if self.verbose; fprintf('Computing G_...\n'); end
            tStart = tic;
            if isempty(self.J_) % compute jacobian first

                self.compute_jacobian();

            end
            % If no residuals, cannot compute gradient
            if isempty(self.Y_)
                self.G = [];
                if self.verbose
                    fprintf('\tCannot compute: R or J is empty.\n');
                end
                return;
            end
            self.G = 2 .* self.J_' * (self.W_ .* self.R_);
            if self.verbose; fprintf('\tDone. Elapsed time is %.4f seconds.\n', toc(tStart)); end
        end

        function solve_hessian(self)
            if self.verbose; fprintf('Solving symbolic hessian_...\n'); end
            tStart = tic;
            h = self.solve_jacobian_(self.jacobian, self.parameters);
            [self.hessian_, input_order] = self.stabilize_expression_(h, true);% last argument is addNull
            self.hessian_func_ = self.expr2func_(self.hessian_, input_order);
            if self.verbose; fprintf('\tDone. Elapsed time is %.4f seconds.\n', toc(tStart)); end
        end

        function compute_hessian(self)
            if self.verbose; fprintf('Computing H_raw_...\n'); end
            tStart = tic;
            if isempty(self.J_) % compute Jacobian first

                self.compute_jacobian();

            end

            if isempty(self.R_)
                self.H_tensor = [];
                if self.verbose; fprintf('\tCannot compute: R is empty.\n'); end
                return;
            end

            inputs = {self.P_, self.X_};
            if nargin(self.hessian_func_) == 3
                inputs = [inputs, self.NULL_];
            end            
	    self.H_tensor = self.hessian_func_(inputs{:});
	    if self.verbose
            fprintf('\tDone. Elapsed time is %.4f seconds.\n', toc(tStart)); end
        end      
        
    end

    %======================================================================
    % UTILITY METHODS
    %======================================================================
    methods
        function mute(self, pv)
            % Sets verbose to false or toggles its state.
            arguments
                self
                pv.toggle (1,1) logical = false
            end
            if pv.toggle
                self.verbose = ~self.verbose;
            else
                self.verbose = false;
            end
            if self.verbose; fprintf('Verbose mode is ON.\n'); else; fprintf('Verbose mode is OFF.\n'); end
        end

        function unmute(self, pv)
            % Sets verbose to true or toggles its state.
            arguments
                self
                pv.toggle (1,1) logical = false
            end
            if pv.toggle || ~self.unmute
                self.mute(toggle=pv.toggle);
            end            
        end

        function arr = convertIfGPU_(self, arr, pv)
            arguments (Input)
                self
            end

            arguments (Input, Repeating)
                arr
            end

            arguments (Input)
                pv.toGPU = true
                pv.force = false % force convert
                % used if useGPU is set after the class instance was
                % initiated
            end

            arguments (Output, Repeating)
                arr
            end

            if ~self.useGPU && ~pv.force, return; end
            
            if pv.toGPU

                func = @(x) gpuArray(x);

            else

                func = @(x) gather(x);

            end

            isGPU = cellfun(@(x) isa(x, 'gpuArray'), arr);
            arr(isGPU~=pv.toGPU)= cellfun(@(x) func(x), arr(isGPU~=pv.toGPU), UniformOutput=false);

        end
    end

    %======================================================================
    % PROTECTED HELPER METHODS
    %======================================================================
    methods (Access = protected)        

        function ordered_props = order_data_props_(self, props)

            props_struct = [];
            if isstruct(props)
                props_struct = props;
                props = fieldnames(props);
            end

            ordered_props = intersect(self.data_order_,props, 'stable');
            if ~isempty(props_struct)
                ordered_props = orderfields(props_struct, ordered_props);
            end

        end

    end


    methods (Access = protected, Static)

        function J = solve_jacobian_(varargin)
            % This is a protected wrapper for the Symbolic Math Toolbox's
            % jacobian function to prevent naming conflicts.
            J = jacobian(varargin{:}); % from Symbolic Math Toolbox
        end

        function func = expr2func_(expr, input_order, pv)

            arguments
                expr {mustBeA(expr, 'sym')}
                input_order (1,:) cell
                pv.returnSparse = false
            end

            func = matlabFunction(expr, Vars = input_order, Sparse=pv.returnSparse);
            
            hasX = has(expr, 'x');
            hasNull = has(expr,'null');
            hasVecInp = hasX | hasNull;
            if ~any(hasVecInp(:)), return; end

            % Now fix the case where (1) expr is a matrix, and (2)
            % at least one of the expressions in expr is x in which case we
            % need to handle the output shape when 'x' is not a scalar

            if any(hasX(:))
                batch_var = 'x';
            elseif any(hasNull(:))
                batch_var = 'null';
            end
            
            func_str = func2str(func);
            if contains(func_str,'reshape')
                func_str = edit_reshape_expr_(func_str, batch_var);                
            end

            if contains(func_str,'sparse')
                func_str = edit_sparse_expr_(func_str, batch_var);
            end
            func = str2func(func_str);

        end

        function y = compute_(expr, input_order, input_values)
            % Numerically evaluates any symbolic expression using matlabFunction.
            arguments
                expr {mustBeA(expr, 'sym')}
                input_order (1,:) cell
                input_values (1,:) cell
            end

            hasX = has(expr,'x');
            % add x to the terms we will subtract this later
            all_but_some_terms_hasX = sum(hasX,'all') && sum(hasX,'all') < numel(hasX);
            if all_but_some_terms_hasX
                expr = expr + sym('x');
            end
            func = matlabFunction(expr, 'Vars', input_order);

            func_str = func2str(func);
            % if it is a matrix make sure that it outputs 3D array when x
            % is a vector
            if ismatrix(expr) && any(hasX,'all') && contains(func_str,'reshape')

                % if contains reshape, last argument will be the shape
                % argument
                ii = find(func_str=='[',1,'last');

                func = str2func([func_str(1:ii), 'numel(x),', func_str(ii+1:end)]);

            end
            y = func(input_values{:});
            % if reshaped, the output wqill be 3D, make it 2D when x_value is
            % scalar
            y = squeeze(y);

            % x must always be input separately to be subtracted out for
            % the scalar terms
            if all_but_some_terms_hasX
                isX = cellfun(@(inp) all(has(inp,'x')), input_order);
                y = y - input_values{isX};
            end
        end

        function [props2clear, props2recomp] = chain_property_changes_(prop)
            % Setting a data property cascades downstream changes. This
            % method returns a comprehensive list of props to be cleared or
            % be recomputed

            arguments (Repeating)
                prop char
            end
            
            [props2clear, props2recomp] = deal({});
            if ismember('X', prop)
                props2clear = [props2clear, 'Y', 'W'];
                props2recomp = [props2recomp, 'YHat', 'G', 'J', 'H_tensor'];
            end

            if ismember('Y', prop)
                props2clear(strcmp(props2clear,'Y')) = [];
                props2recomp = [props2recomp,'G', 'J', 'H_tensor'];
            end            

            if ismember('P', prop)
                props2clear(strcmp(props2clear,'P')) = [];
                props2recomp = [props2recomp, 'YHat', 'G', 'J', 'H_tensor'];
            end

            if ismember('W', prop)
                props2clear(strcmp(props2clear,'W')) = [];
                props2recomp = [props2recomp, 'G', 'J', 'H_tensor'];
            end

            if ismember('YHat', prop)
                props2clear(strcmp(props2clear,'YHat')) = [];
                props2recomp = [props2recomp, 'YHat', 'G', 'J', 'H_tensor'];
            end

            if ismember('G', prop)
                props2clear(strcmp(props2clear,'G')) = [];
                props2recomp = [props2recomp, 'G', 'J', 'H_tensor'];
            end

            if ismember('J', prop)
                props2clear(strcmp(props2clear,'J')) = [];
                props2recomp = [props2recomp, 'J', 'H_tensor'];
            end

            if any(ismember(prop, {'H','H_tensor'}))
                props2clear(strcmp(props2clear,'H_tensor')) = [];
                props2recomp = [props2recomp, 'H_tensor'];
            end
            
            props2recomp = unique(props2recomp, 'stable');

        end
        % Misc
        function [y_interp, x_interp] = interpolate_breaks_(y, x)

            step = mode(diff(x));

            x_interp = (x(1):step:x(end))';
            y_interp = interp1(x, y, x_interp, 'linear');

        end

    end

end

%% LOCAL HELPER FUNCTIONS
function aic = calculate_aic_(residuals, n_param)

residuals = residuals(:);
n_sample = numel(residuals);
rss = sum(residuals.^2);
log_lik = -n_sample / 2 * (log(2*pi)+log(rss/n_sample) + 1);
aic = 2*n_param - 2*log_lik;
if n_sample / n_param < 40
    % correction for low sample sizes
    aic = aic + (2*n_param*(n_param + 1)) / (n_sample - n_param - 1);

end
end

% Following functions fix functions created by solvers to handle non-scalar
% entries (when x or null is a vector)
% matlabFunction outputs a function handle that assumes the inputs are all scalar
function func_str = edit_reshape_expr_(func_str, batch_var)
% EDIT_RESHAPE_EXPR_ Injects a batch dimension into reshape calls.
%
%   func_str = edit_reshape_expr_(func_str, 'x')
%
%   Transforms: reshape(vals, [m, n])
%   Into:       reshape(vals, numel(x), [m, n])
%
%   This ensures that when 'vals' is a vectorized batch (N x M*N),
%   the output becomes a 3D array (N x M x N) or similar, preserving
%   the batch dimension.

arguments
    func_str char
    batch_var char = 'x' % Default batch variable name
end

% Pattern to find the size argument of a reshape call.
% Matches: reshape(..., [size_args] OR size_var )
% We capture the start of the second argument (the size).
pattern = 'reshape\s*\(\s*(?:\[.*?\]|[^,]+)\s*,\s*(\[.*?\]|[^,\)]+)';

[~, tokenIndices] = regexp(func_str, pattern, 'tokens', 'tokenExtents');
if ~isempty(tokenIndices)
    % We only expect one reshape per function in this context,
    % but let's handle the first one found.
    idx = tokenIndices{1}(1);

    % Check if the size argument is just '1' (scalar case),
    % which might need special handling, but usually we just prepend.

    % Inject 'numel(batch_var),' before the existing size argument
    injection = sprintf('numel(%s), ', batch_var);

    func_str = [func_str(1:idx), injection, func_str(idx+1:end)];
end

end

function func_str = edit_sparse_expr_(func_str, batch_var)
    % EDIT_SPARSE_EXPR_ Converts sparse() calls to 3D array reshape() calls.
    %
    %   Transforms: sparse(rows, cols, vals, m, n)
    %   Into:       reshape(vals, numel(batch_var), m, n)
    %
    %   Output Size: (N x m x n)  <-- A stack of dense matrices
    
    arguments
        func_str char
        batch_var char = 'null' 
    end

    % Pattern to capture the 5 arguments of sparse
    % 1: Rows, 2: Cols, 3: Values, 4: m, 5: n
    pat = 'sparse\s*\(\s*(\[[\d\s,]+\])\s*,\s*(\[[\d\s,]+\])\s*,\s*(.+?)\s*,\s*(\d+)\s*,\s*(\d+)\s*\)';
    
    % Find start/end of the match to ensure clean replacement
    [start_idx, end_idx] = regexp(func_str, pat, 'start', 'end', 'once');
    tokens = regexp(func_str, pat, 'tokens', 'once');
    
    if ~isempty(tokens) && ~isempty(start_idx)
        % We don't need rows_lit or cols_lit if we assume full dense output
        val_expr = tokens{3}; 
        m_lit    = tokens{4}; 
        n_lit    = tokens{5};
        
        % The New Code: reshape(values, N, m, n)
        % This creates an N x 2 x 2 array.

        new_code = sprintf('sparse(reshape(%s, numel(%s), %s*%s))', ...
                           val_expr, batch_var, m_lit, n_lit);
        
        % Replace the entire sparse(...) string with the new reshape(...) string
        func_str = [func_str(1:start_idx-1), ...
                    new_code, ...
                    func_str(end_idx+1:end)];
    end
end
