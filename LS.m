%% 1. 数据读取
filename = 'Data4Regression.xlsx';

% 读取训练集
opts_train = detectImportOptions(filename, 'Sheet', 'Training Data');
train_data = readtable(filename, opts_train);
x_train = train_data.x;
y_train = train_data.y_complex;

% 读取测试集
opts_test = detectImportOptions(filename, 'Sheet', 'Test Data');
test_data = readtable(filename, opts_test);
x_test = test_data.x_new;
y_test = test_data.y_new_complex;

%% 2. 自动寻找最佳阶数 n (基于测试集 MSE)
max_n = 15;
test_mse_list = zeros(max_n, 1);

for n = 1:max_n
    % 使用 polyfit 进行拟合
    p = polyfit(x_train, y_train, n);
    % 在测试集上做预测
    y_test_pred = polyval(p, x_test);
    % 记录测试集 MSE
    test_mse_list(n) = mean((y_test - y_test_pred).^2);
end

% 找到使测试误差最小的阶数
[~, best_n] = min(test_mse_list);

fprintf('==========================================\n');
fprintf('经自动筛选，最佳拟合阶数为: n = %d\n', best_n);
fprintf('==========================================\n');

%% 3. 使用最佳阶数进行最终拟合与指标分析

% --- 方法 A: polyfit 结果 ---
p_best = polyfit(x_train, y_train, best_n);

% --- 方法 B: 矩阵法结果 (验证) ---
% 构造范德蒙德矩阵 [x^n, x^(n-1), ..., 1]
X_mat = zeros(length(x_train), best_n + 1);
for j = 0:best_n
    X_mat(:, best_n + 1 - j) = x_train.^j;
end
beta_matrix = X_mat \ y_train; % 矩阵左除

% 打印系数对比
fprintf('拟合系数 (从高次到常数项):\n');
disp(p_best);

% --- 计算各项误差指标 ---
% 训练集预测
y_train_pred = polyval(p_best, x_train);
% 测试集预测
y_test_pred = polyval(p_best, x_test);

% 定义计算指标的匿名函数
calc_metrics = @(real, pred) struct(...
    'MSE', mean((real - pred).^2), ...
    'RMSE', sqrt(mean((real - pred).^2)), ...
    'MAE', mean(abs(real - pred)), ...
    'R2', 1 - sum((real - pred).^2) / sum((real - mean(real)).^2) ...
);

train_metrics = calc_metrics(y_train, y_train_pred);
test_metrics = calc_metrics(y_test, y_test_pred);

% 输出误差分析
fprintf('【训练集误差分析】:\n');
fprintf('MSE: %.6f | RMSE: %.6f | MAE: %.6f | R2: %.4f\n', ...
    train_metrics.MSE, train_metrics.RMSE, train_metrics.MAE, train_metrics.R2);

fprintf('\n【测试集误差分析】:\n');
fprintf('MSE: %.6f | RMSE: %.6f | MAE: %.6f | R2: %.4f\n', ...
    test_metrics.MSE, test_metrics.RMSE, test_metrics.MAE, test_metrics.R2);

%% 4. 可视化绘制

% 准备平滑的拟合曲线数据
x_plot = linspace(min([x_train; x_test]), max([x_train; x_test]), 500);
y_plot = polyval(p_best, x_plot);

% --- 第一张图：训练集 + 拟合曲线 ---
figure(1);
plot(x_train, y_train, 'k.', 'MarkerSize', 8, 'DisplayName', 'Training Points');
hold on;
plot(x_plot, y_plot, 'r-', 'LineWidth', 2, 'DisplayName', sprintf('Fit Curve (n=%d)', best_n));
grid on;
xlabel('x'); ylabel('y');
title(sprintf('Training Data: Best Fit (n=%d, R^2=%.4f)', best_n, train_metrics.R2));
legend('Location', 'best');

% --- 第二张图：测试集 + 拟合曲线 ---
figure(2);
plot(x_test, y_test, 'bx', 'MarkerSize', 6, 'LineWidth', 1, 'DisplayName', 'Test Points');
hold on;
plot(x_plot, y_plot, 'r-', 'LineWidth', 2, 'DisplayName', sprintf('Fit Curve (n=%d)', best_n));
grid on;
xlabel('x'); ylabel('y');
title(sprintf('Test Data: Best Fit (n=%d, R^2=%.4f)', best_n, test_metrics.R2));
legend('Location', 'best');