%% 1. 数据加载
% 假设数据已在工作空间，或通过以下方式读取
filename = 'Data4Regression.xlsx';
train_data = readtable(filename, 'Sheet', 'Training Data');
test_data = readtable(filename, 'Sheet', 'Test Data');

x_train = train_data.x;
y_train = train_data.y_complex;
x_test = test_data.x_new;
y_test = test_data.y_new_complex;

%% 2. 训练 GPR 模型
% 使用平方指数核函数，并开启数据标准化（非常重要，能显著提升稳定性）
gprMdl = fitrgp(x_train, y_train, 'KernelFunction', 'squaredexponential', 'Standardize', true);

%% 3. 在测试集上进行预测
% y_pred 是预测值，y_sd 是预测的标准差（用于计算置信区间）
[y_pred, y_sd] = predict(gprMdl, x_test);

%% 4. 定量性能评估 (补充部分)
% 计算残差
residuals = y_test - y_pred;

% 计算 MSE (均方误差)
mse_val = mean(residuals.^2);

% 计算 RMSE (均方根误差)
rmse_val = sqrt(mse_val);

% 计算 MAE (平均绝对误差)
mae_val = mean(abs(residuals));

% 计算 R-squared (拟合优度)
SSres = sum(residuals.^2);
SStotal = sum((y_test - mean(y_test)).^2);
r2_val = 1 - (SSres / SStotal);
% 计算训练集性能评估
[y_train_pred, y_train_sd] = predict(gprMdl, x_train);

% 计算训练集残差
residuals_train = y_train - y_train_pred;

% 计算训练集 MSE (均方误差)
mse_train = mean(residuals_train.^2);

% 计算训练集 RMSE (均方根误差)
rmse_train = sqrt(mse_train);

% 计算训练集 MAE (平均绝对误差)
mae_train = mean(abs(residuals_train));

% 计算训练集 R-squared (拟合优度)
SSres_train = sum(residuals_train.^2);
SStotal_train = sum((y_train - mean(y_train)).^2);
r2_train = 1 - (SSres_train / SStotal_train);

% 输出到控制台
fprintf('==========================================\n');
fprintf('   高斯过程回归 (GPR) 训练集性能评估\n');
fprintf('==========================================\n');
fprintf('均方误差 (MSE):       %.6f\n', mse_train);
fprintf('均方根误差 (RMSE):    %.6f\n', rmse_train);
fprintf('平均绝对误差 (MAE):    %.6f\n', mae_train);
fprintf('拟合优度 (R-squared):  %.4f\n', r2_train);
fprintf('==========================================\n');
fprintf('==========================================\n');
fprintf('   高斯过程回归 (GPR) 测试集性能评估\n');
fprintf('==========================================\n');
fprintf('均方误差 (MSE):       %.6f\n', mse_val);
fprintf('均方根误差 (RMSE):    %.6f\n', rmse_val);
fprintf('平均绝对误差 (MAE):    %.6f\n', mae_val);
fprintf('拟合优度 (R-squared):  %.4f\n', r2_val);
fprintf('==========================================\n');


%% 5. 可视化
figure('Color', 'w', 'Name', 'GPR 拟合分析');
hold on;

% 准备绘图用的平滑曲线数据 (为了让曲线更丝滑)
x_plot = linspace(min(x_train), max(x_train), 500)';
[y_plot, y_plot_sd] = predict(gprMdl, x_plot);

% 绘制 95% 置信区间 (阴影部分：预测值 ± 1.96*标准差)
fill([x_plot; flipud(x_plot)], [y_plot + 1.96*y_plot_sd; flipud(y_plot - 1.96*y_plot_sd)], ...
     [0.85 0.85 1], 'EdgeColor', 'none', 'DisplayName', '95% Confidence Interval');

% 绘制原始数据
plot(x_train, y_train, 'k.', 'MarkerSize', 8, 'DisplayName', 'Training Data');
plot(x_test, y_test, 'rx', 'MarkerSize', 6, 'DisplayName', 'Test Data (Ground Truth)');

% 绘制拟合主线
plot(x_plot, y_plot, 'b-', 'LineWidth', 2, 'DisplayName', 'GPR Prediction');

grid on;
xlabel('x'); ylabel('y');
title(['GPR 拟合结果 (Test R^2 = ', num2str(r2_val, '%.4f'), ')']);
legend('Location', 'best');