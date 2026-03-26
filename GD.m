%% 梯度下降拟合多项式 (加强版)
clear; clc; close all;

filename = 'Data4Regression.xlsx';
train_data = readtable(filename, 'Sheet', 'Training Data');
x_train_raw = train_data.x;
y_train = train_data.y_complex;

% 读取测试集数据用于评估
opts_test = detectImportOptions(filename, 'Sheet', 'Test Data');
test_data = readtable(filename, opts_test);
x_test_raw = test_data.x_new;
y_test = test_data.y_new_complex;

n = 11;  % 多项式阶数
m = length(x_train_raw);

fprintf('========== 梯度下降法拟合多项式 ==========\n');
fprintf('多项式阶数: n = %d\n', n);
fprintf('训练样本数: m = %d\n', m);
fprintf('测试样本数: %d\n', length(x_test_raw));

%% 1. 构造多项式矩阵并进行 Z-score 标准化
X_raw = zeros(m, n);
for j = 1:n
    X_raw(:, j) = x_train_raw .^ (n - j + 1);
end
mu = mean(X_raw);
sigma = std(X_raw);
X_scaled = (X_raw - mu) ./ sigma; 
X_train = [X_scaled, ones(m, 1)]; % 加上常数项

%% 2. 梯度下降设置
alpha = 0.001;            % 学习率
iterations = 1000000;     % 迭代次数
theta = zeros(n + 1, 1);
loss_history = zeros(iterations, 1);

fprintf('正在进行 %d 次迭代，请稍候...\n', iterations);
tic;  % 开始计时
for i = 1:iterations
    y_pred = X_train * theta;
    error = y_pred - y_train;
    gradient = (1/m) * (X_train' * error);
    theta = theta - alpha * gradient;
    loss_history(i) = (1/(2*m)) * sum(error.^2);
    
    % 每10万次迭代输出一次进度
    if mod(i, 100000) == 0
        fprintf('  迭代进度: %d/%d (%.1f%%), 当前损失: %.6f\n', ...
            i, iterations, i/iterations*100, loss_history(i));
    end
end
elapsed_time = toc;
fprintf('训练完成！耗时: %.2f 秒\n', elapsed_time);

%% 3. 与最小二乘法 (LS) 对比
% 最小二乘法直接求解
beta_ls = [X_raw, ones(m, 1)] \ y_train;
y_pred_ls = [X_raw, ones(m, 1)] * beta_ls;
mse_ls = mean((y_train - y_pred_ls).^2);

% 梯度下降法在训练集上的预测
y_train_pred_gd = X_train * theta;
mse_gd = mean((y_train - y_train_pred_gd).^2);

fprintf('\n========== 训练集性能对比 ==========\n');
fprintf('最小二乘法 MSE: %.6f\n', mse_ls);
fprintf('梯度下降法 MSE: %.6f (迭代 %d 次后)\n', mse_gd, iterations);
fprintf('MSE 差异: %.6f\n', abs(mse_gd - mse_ls));

%% 4. 计算梯度下降法的完整评估指标（训练集）
% 计算训练集指标
train_rmse_gd = sqrt(mse_gd);
train_mae_gd = mean(abs(y_train - y_train_pred_gd));
train_r2_gd = 1 - sum((y_train - y_train_pred_gd).^2) / sum((y_train - mean(y_train)).^2);

fprintf('\n========== 梯度下降法 - 训练集详细指标 ==========\n');
fprintf('MSE  (均方误差):     %.6f\n', mse_gd);
fprintf('RMSE (均方根误差):   %.6f\n', train_rmse_gd);
fprintf('MAE  (平均绝对误差): %.6f\n', train_mae_gd);
fprintf('R²   (决定系数):     %.4f\n', train_r2_gd);

%% 5. 在测试集上进行预测并计算指标
% 构造测试集的多项式特征矩阵
m_test = length(x_test_raw);
X_test_raw = zeros(m_test, n);
for j = 1:n
    X_test_raw(:, j) = x_test_raw .^ (n - j + 1);
end
X_test_scaled = (X_test_raw - mu) ./ sigma;
X_test = [X_test_scaled, ones(m_test, 1)];

% 使用梯度下降得到的参数进行预测
y_test_pred_gd = X_test * theta;

% 计算测试集指标
test_mse_gd = mean((y_test - y_test_pred_gd).^2);
test_rmse_gd = sqrt(test_mse_gd);
test_mae_gd = mean(abs(y_test - y_test_pred_gd));
test_r2_gd = 1 - sum((y_test - y_test_pred_gd).^2) / sum((y_test - mean(y_test)).^2);

fprintf('\n========== 梯度下降法 - 测试集详细指标 ==========\n');
fprintf('MSE  (均方误差):     %.6f\n', test_mse_gd);
fprintf('RMSE (均方根误差):   %.6f\n', test_rmse_gd);
fprintf('MAE  (平均绝对误差): %.6f\n', test_mae_gd);
fprintf('R²   (决定系数):     %.4f\n', test_r2_gd);

%% 6. 计算最小二乘法的测试集指标（作为对比）
% 使用最小二乘法系数进行预测
% 注意：最小二乘法的系数对应的是原始特征（未标准化）
beta_ls_full = [X_raw, ones(m, 1)] \ y_train;

% 构造测试集的原始特征矩阵（未标准化）
X_test_raw_full = zeros(m_test, n);
for j = 1:n
    X_test_raw_full(:, j) = x_test_raw .^ (n - j + 1);
end
X_test_full = [X_test_raw_full, ones(m_test, 1)];

y_test_pred_ls = X_test_full * beta_ls_full;

test_mse_ls = mean((y_test - y_test_pred_ls).^2);
test_rmse_ls = sqrt(test_mse_ls);
test_mae_ls = mean(abs(y_test - y_test_pred_ls));
test_r2_ls = 1 - sum((y_test - y_test_pred_ls).^2) / sum((y_test - mean(y_test)).^2);

fprintf('\n========== 最小二乘法 - 测试集详细指标 ==========\n');
fprintf('MSE  (均方误差):     %.6f\n', test_mse_ls);
fprintf('RMSE (均方根误差):   %.6f\n', test_rmse_ls);
fprintf('MAE  (平均绝对误差): %.6f\n', test_mae_ls);
fprintf('R²   (决定系数):     %.4f\n', test_r2_ls);

%% 7. 方法对比总结
fprintf('\n========== 方法对比总结 ==========\n');
fprintf('%-15s %-15s %-15s\n', '指标', '梯度下降法', '最小二乘法');
fprintf('%-15s %-15s %-15s\n', '---------', '---------', '---------');
fprintf('%-15s %-15.6f %-15.6f\n', '训练集 MSE', mse_gd, mse_ls);
fprintf('%-15s %-15.6f %-15.6f\n', '测试集 MSE', test_mse_gd, test_mse_ls);
fprintf('%-15s %-15.4f %-15.4f\n', '测试集 R²', test_r2_gd, test_r2_ls);

%% 8. 可视化绘制 - 改进版
figure(1);
% 绘制原始数据点
plot(x_train_raw, y_train, 'k.', 'MarkerSize', 8, 'DisplayName', 'Training Data');
hold on;

% 绘制拟合曲线
x_plot = linspace(min(x_train_raw), max(x_train_raw), 500)';
X_plot_raw = zeros(500, n);
for j = 1:n
    X_plot_raw(:, j) = x_plot.^(n-j+1);
end
X_plot_scaled = (X_plot_raw - mu) ./ sigma;
y_plot_gd = [X_plot_scaled, ones(500, 1)] * theta;

plot(x_plot, y_plot_gd, 'r-', 'LineWidth', 2, 'DisplayName', sprintf('Gradient Descent (n=%d, R²=%.4f)', n, train_r2_gd));

% 图形美化
grid on;
xlabel('x', 'FontSize', 12);
ylabel('y', 'FontSize', 12);
title(sprintf('梯度下降法拟合结果 - 训练集 (n=%d, MSE=%.6f, R²=%.4f)', n, mse_gd, train_r2_gd), 'FontSize', 14);
legend('Location', 'best');
hold off;

%% 9. 测试集预测效果图
figure(2);
plot(x_test_raw, y_test, 'bx', 'MarkerSize', 6, 'DisplayName', 'Test Data (Actual)');
hold on;

% 按x排序以便绘制平滑曲线
[x_test_sorted, idx] = sort(x_test_raw);
y_test_pred_sorted = y_test_pred_gd(idx);

plot(x_test_sorted, y_test_pred_sorted, 'r-', 'LineWidth', 2, 'DisplayName', sprintf('Gradient Descent Prediction (R²=%.4f)', test_r2_gd));

grid on;
xlabel('x', 'FontSize', 12);
ylabel('y', 'FontSize', 12);
title(sprintf('梯度下降法测试集预测结果 (n=%d, MSE=%.6f, R²=%.4f)', n, test_mse_gd, test_r2_gd), 'FontSize', 14);
legend('Location', 'best');
hold off;

%% 10. 损失函数下降曲线
figure(3);
semilogy(1:iterations, loss_history, 'b-', 'LineWidth', 1.5);
grid on;
xlabel('迭代次数', 'FontSize', 12);
ylabel('损失函数值 J(θ)', 'FontSize', 12);
title('梯度下降法损失函数收敛曲线', 'FontSize', 14);
xlim([1, iterations]);

%% 11. 误差对比柱状图
figure(4);
metrics = {'MSE', 'RMSE', 'MAE'};
gd_values = [test_mse_gd, test_rmse_gd, test_mae_gd];
ls_values = [test_mse_ls, test_rmse_ls, test_mae_ls];

bar_data = [gd_values; ls_values]';
bar(bar_data);
set(gca, 'XTickLabel', metrics);
xlabel('评估指标', 'FontSize', 12);
ylabel('误差值', 'FontSize', 12);
title('梯度下降法与最小二乘法测试集误差对比', 'FontSize', 14);
legend('梯度下降法', '最小二乘法', 'Location', 'best');
grid on;