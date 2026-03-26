%% 1. 数据读取
clear; clc; close all;

filename = 'Data4Regression.xlsx';
train_data = readtable(filename, 'Sheet', 'Training Data');
test_data = readtable(filename, 'Sheet', 'Test Data');

x_train_raw = train_data.x;
y_train = train_data.y_complex;
x_test_raw = test_data.x_new;
y_test = test_data.y_new_complex;

n = 11; % 阶数
m = length(x_train_raw);
m_test = length(x_test_raw);

fprintf('========== 牛顿法多项式拟合 ==========\n');
fprintf('多项式阶数: n = %d\n', n);
fprintf('训练样本数: m = %d\n', m);
fprintf('测试样本数: %d\n\n', m_test);

%% 2. 构造设计矩阵与标准化
X_raw = zeros(m, n);
for j = 1:n
    X_raw(:, j) = x_train_raw .^ (n - j + 1);
end

% Z-score 标准化 (牛顿法也建议标准化以防止海森矩阵病态)
mu = mean(X_raw);
sigma = std(X_raw);
X_scaled = (X_raw - mu) ./ sigma;
X_train = [X_scaled, ones(m, 1)];

%% 3. 牛顿法求解 (Newton's Method)
% 初始参数向量
theta = zeros(n + 1, 1);

% 计算梯度 (Gradient)
% g = (1/m) * X' * (X*theta - y)
g = (1/m) * X_train' * (X_train * theta - y_train);

% 计算海森矩阵 (Hessian)
% 对于线性回归，Hessian 矩阵是常数矩阵: H = (1/m) * X' * X
H = (1/m) * (X_train' * X_train);

% 牛顿法更新公式: theta = theta - inv(H) * g
% 在 MATLAB 中，使用 \ 代替 inv(H)*g 以提高数值稳定性
theta = theta - H \ g; 

fprintf('牛顿法计算完成（线性问题仅需 1 次迭代）。\n');

%% 4. 训练集预测与误差分析
y_train_pred = X_train * theta;

% 训练集指标计算
train_mse = mean((y_train - y_train_pred).^2);
train_rmse = sqrt(train_mse);
train_mae = mean(abs(y_train - y_train_pred));
train_r2 = 1 - sum((y_train - y_train_pred).^2) / sum((y_train - mean(y_train)).^2);

fprintf('\n========== 牛顿法 - 训练集详细指标 ==========\n');
fprintf('MSE  (均方误差):     %.6f\n', train_mse);
fprintf('RMSE (均方根误差):   %.6f\n', train_rmse);
fprintf('MAE  (平均绝对误差): %.6f\n', train_mae);
fprintf('R²   (决定系数):     %.4f\n', train_r2);

%% 5. 测试集预测与误差分析
X_test_raw = zeros(m_test, n);
for j = 1:n
    X_test_raw(:, j) = x_test_raw .^ (n - j + 1);
end
X_test_scaled = (X_test_raw - mu) ./ sigma;
X_test = [X_test_scaled, ones(m_test, 1)];

y_test_pred = X_test * theta;

% 测试集指标计算
test_mse = mean((y_test - y_test_pred).^2);
test_rmse = sqrt(test_mse);
test_mae = mean(abs(y_test - y_test_pred));
test_r2 = 1 - sum((y_test - y_test_pred).^2) / sum((y_test - mean(y_test)).^2);

fprintf('\n========== 牛顿法 - 测试集详细指标 ==========\n');
fprintf('MSE  (均方误差):     %.6f\n', test_mse);
fprintf('RMSE (均方根误差):   %.6f\n', test_rmse);
fprintf('MAE  (平均绝对误差): %.6f\n', test_mae);
fprintf('R²   (决定系数):     %.4f\n', test_r2);

%% 6. 与最小二乘法对比验证
% 最小二乘法直接求解（验证牛顿法的正确性）
beta_ls = [X_raw, ones(m, 1)] \ y_train;
y_train_pred_ls = [X_raw, ones(m, 1)] * beta_ls;
train_mse_ls = mean((y_train - y_train_pred_ls).^2);

X_test_raw_full = zeros(m_test, n);
for j = 1:n
    X_test_raw_full(:, j) = x_test_raw .^ (n - j + 1);
end
X_test_full = [X_test_raw_full, ones(m_test, 1)];
y_test_pred_ls = X_test_full * beta_ls;
test_mse_ls = mean((y_test - y_test_pred_ls).^2);

fprintf('\n========== 方法验证（牛顿法 vs 最小二乘法）==========\n');
fprintf('牛顿法训练集 MSE:     %.6f\n', train_mse);
fprintf('最小二乘法训练集 MSE: %.6f\n', train_mse_ls);
fprintf('MSE 差异:              %.2e\n', abs(train_mse - train_mse_ls));
fprintf('\n牛顿法测试集 MSE:     %.6f\n', test_mse);
fprintf('最小二乘法测试集 MSE: %.6f\n', test_mse_ls);
fprintf('MSE 差异:              %.2e\n', abs(test_mse - test_mse_ls));

%% 7. 模型性能分析总结
fprintf('\n========== 模型性能分析 ==========\n');
fprintf('1. 训练集与测试集对比:\n');
fprintf('   - 训练集 R² = %.4f, 测试集 R² = %.4f\n', train_r2, test_r2);
fprintf('   - R² 差异: %.4f\n', train_r2 - test_r2);

if train_r2 - test_r2 > 0.1
    fprintf('   ⚠️ 注意: 训练集 R² 明显高于测试集，存在过拟合风险\n');
elseif train_r2 - test_r2 < -0.05
    fprintf('   ⚠️ 注意: 测试集 R² 高于训练集，可能存在欠拟合\n');
else
    fprintf('   ✓ 良好: 训练集与测试集表现接近，模型泛化能力较好\n');
end

fprintf('\n2. 误差分析:\n');
fprintf('   - 训练集 RMSE = %.6f, 测试集 RMSE = %.6f\n', train_rmse, test_rmse);
fprintf('   - 误差差异: %.6f\n', abs(train_rmse - test_rmse));
fprintf('   - 训练集 MAE = %.6f, 测试集 MAE = %.6f\n', train_mae, test_mae);

fprintf('\n3. 模型解释能力:\n');
if test_r2 >= 0.8
    fprintf('   - R² = %.4f, 模型解释能力很强\n', test_r2);
elseif test_r2 >= 0.6
    fprintf('   - R² = %.4f, 模型解释能力较强\n', test_r2);
elseif test_r2 >= 0.4
    fprintf('   - R² = %.4f, 模型解释能力中等\n', test_r2);
else
    fprintf('   - R² = %.4f, 模型解释能力较弱\n', test_r2);
end

%% 8. 准备绘图数据（关键修正：在这里定义 x_plot_raw 和 y_plot）
x_plot_raw = linspace(min(x_train_raw), max(x_train_raw), 500)';
X_plot_raw = zeros(500, n);
for j = 1:n
    X_plot_raw(:, j) = x_plot_raw .^ (n - j + 1);
end
X_plot_scaled = (X_plot_raw - mu) ./ sigma;
y_plot = [X_plot_scaled, ones(500, 1)] * theta;

%% 9. 可视化 - 训练集拟合效果
figure(1);
subplot(2,1,1);
plot(x_train_raw, y_train, 'k.', 'MarkerSize', 8, 'DisplayName', 'Training Data');
hold on;
plot(x_plot_raw, y_plot, 'r-', 'LineWidth', 2, 'DisplayName', 'Newton Fit Curve');
grid on;
xlabel('x', 'FontSize', 11);
ylabel('y', 'FontSize', 11);
title(sprintf('训练集拟合效果 (n=%d, R²=%.4f, RMSE=%.4f)', n, train_r2, train_rmse), 'FontSize', 12);
legend('Location', 'best');
hold off;

% 可视化 - 测试集预测效果
subplot(2,1,2);
plot(x_test_raw, y_test, 'bx', 'MarkerSize', 6, 'DisplayName', 'Test Data (Actual)');
hold on;
% 按x排序后绘制预测曲线（避免连线混乱）
[x_test_sorted, idx] = sort(x_test_raw);
y_test_pred_sorted = y_test_pred(idx);
plot(x_test_sorted, y_test_pred_sorted, 'r-', 'LineWidth', 2, 'DisplayName', 'Newton Prediction');
grid on;
xlabel('x', 'FontSize', 11);
ylabel('y', 'FontSize', 11);
title(sprintf('测试集预测效果 (n=%d, R²=%.4f, RMSE=%.4f)', n, test_r2, test_rmse), 'FontSize', 12);
legend('Location', 'best');
hold off;

%% 10. 残差分析图
figure(2);
% 训练集残差
train_residuals = y_train - y_train_pred;
% 测试集残差
test_residuals = y_test - y_test_pred;

subplot(2,1,1);
plot(y_train_pred, train_residuals, 'k.', 'MarkerSize', 6);
grid on;
xlabel('预测值', 'FontSize', 11);
ylabel('残差', 'FontSize', 11);
title(sprintf('训练集残差图 (均值为 %.4f, 标准差为 %.4f)', mean(train_residuals), std(train_residuals)), 'FontSize', 12);
hold on;
plot([min(y_train_pred), max(y_train_pred)], [0, 0], 'r--', 'LineWidth', 1.5);
legend('残差点', '零线', 'Location', 'best');
hold off;

subplot(2,1,2);
plot(y_test_pred, test_residuals, 'b.', 'MarkerSize', 6);
grid on;
xlabel('预测值', 'FontSize', 11);
ylabel('残差', 'FontSize', 11);
title(sprintf('测试集残差图 (均值为 %.4f, 标准差为 %.4f)', mean(test_residuals), std(test_residuals)), 'FontSize', 12);
hold on;
plot([min(y_test_pred), max(y_test_pred)], [0, 0], 'r--', 'LineWidth', 1.5);
legend('残差点', '零线', 'Location', 'best');
hold off;

%% 11. 指标对比柱状图
figure(3);
metrics = {'MSE', 'RMSE', 'MAE'};
train_values = [train_mse, train_rmse, train_mae];
test_values = [test_mse, test_rmse, test_mae];

bar_data = [train_values; test_values]';
bar(bar_data);
set(gca, 'XTickLabel', metrics);
xlabel('评估指标', 'FontSize', 12);
ylabel('误差值', 'FontSize', 12);
title('牛顿法 - 训练集与测试集误差对比', 'FontSize', 14);
legend('训练集', '测试集', 'Location', 'best');
grid on;

%% 12. 输出三线表格式数据（LaTeX格式）
fprintf('\n========== 三线表格式数据（可直接复制到报告） ==========\n');
fprintf('\n\\begin{table}[htbp]\n');
fprintf('\\centering\n');
fprintf('\\caption{牛顿法多项式回归模型性能评估结果（阶数 n=%d）}\n', n);
fprintf('\\begin{tabular}{lcc}\n');
fprintf('\\toprule\n');
fprintf('指标 & 训练集 & 测试集 \\\\\n');
fprintf('\\midrule\n');
fprintf('MSE  & %.6f & %.6f \\\\\n', train_mse, test_mse);
fprintf('RMSE & %.6f & %.6f \\\\\n', train_rmse, test_rmse);
fprintf('MAE  & %.6f & %.6f \\\\\n', train_mae, test_mae);
fprintf('R²   & %.4f & %.4f \\\\\n', train_r2, test_r2);
fprintf('\\bottomrule\n');
fprintf('\\end{tabular}\n');
fprintf('\\label{tab:newton_performance}\n');
fprintf('\\end{table}\n');

%% 13. 输出模型系数（可选）
fprintf('\n========== 模型系数 ==========\n');
fprintf('多项式系数 (从高次到常数项):\n');
for i = 1:length(theta)
    if i <= n
        fprintf('θ_%d (x^%d): %.6f\n', i-1, n-i+1, theta(i));
    else
        fprintf('θ_%d (常数项): %.6f\n', i-1, theta(i));
    end
end

fprintf('\n==========================================\n');
fprintf('程序运行完成！\n');
fprintf('==========================================\n');