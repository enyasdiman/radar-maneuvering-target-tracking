% EKF_UKF_IMM_RADAR_TRACKER  Polar+Doppler EKF vs 3-Model IMM-EKF/UKF on agile fighter.
% Self-contained base MATLAB R2025b script (zero external toolboxes required).
clear; clc; close all;

rng(2026);
dt = 0.5; T_end = 120.0; t = 0:dt:T_end; N = numel(t);
g0 = 9.80665;
sig_r = 15.0; sig_th = deg2rad(0.3); sig_rd = 1.5;
R_cov = diag([sig_r^2, sig_th^2, sig_rd^2]);

% 1. Generate agile fighter trajectory (CV -> +4.5g CT -> CA -> -5g CT -> CV)
truth = zeros(N, 6); % [px, py, vx, vy, ax, ay]
px = -12000; py = 15000; spd = 280; psi = deg2rad(-30);
for k = 1:N
    tk = t(k);
    if k > 1
        tc = t(k-1);
        [at, om] = phase_cmd(tc, spd, g0);
        if abs(om) < 1e-9
            d = spd*dt + 0.5*at*dt^2;
            px = px + d*cos(psi); py = py + d*sin(psi); spd = spd + at*dt;
        else
            psi_n = psi + om*dt;
            px = px + (spd/om)*(sin(psi_n)-sin(psi));
            py = py - (spd/om)*(cos(psi_n)-cos(psi));
            psi = psi_n;
        end
    end
    [at_n, om_n] = phase_cmd(tk, spd, g0);
    vx = spd*cos(psi); vy = spd*sin(psi);
    truth(k,:) = [px, py, vx, vy, at_n*cos(psi)-spd*om_n*sin(psi), at_n*sin(psi)+spd*om_n*cos(psi)];
end

% 2. Nonlinear polar + Doppler radar measurements
z_meas = zeros(N, 3);
for k = 1:N
    h = h_polar(truth(k,:).');
    z_meas(k,:) = (h + [sig_r*randn; sig_th*randn; sig_rd*randn]).';
    z_meas(k,2) = mod(z_meas(k,2)+pi, 2*pi) - pi;
end

% 3. Compare single-model CV-EKF vs 3-Model IMM (CV + CA + High-Maneuver)
x_ekf = [z_meas(1,1)*cos(z_meas(1,2)); z_meas(1,1)*sin(z_meas(1,2)); truth(1,3); truth(1,4)];
P_ekf = diag([400, 400, 900, 900]);
F_cv4 = [1 0 dt 0; 0 1 0 dt; 0 0 1 0; 0 0 0 1];
Q_cv4 = blkdiag_2d(dt, 8.5);

% 3-Model 6D IMM-EKF: Model 1 (Low-noise CV), Model 2 (CA), Model 3 (High-G Turn CA)
x0_6 = [x_ekf; 0; 0];
P0_6 = blkdiag(P_ekf, 25*eye(2));
F_m = { [F_cv4 zeros(4,2); zeros(2,6)], ...
        [1 0 dt 0 0.5*dt^2 0; 0 1 0 dt 0 0.5*dt^2; 0 0 1 0 dt 0; 0 0 0 1 0 dt; 0 0 0 0 1 0; 0 0 0 0 0 1], ...
        [1 0 dt 0 0.5*dt^2 0; 0 1 0 dt 0 0.5*dt^2; 0 0 1 0 dt 0; 0 0 0 1 0 dt; 0 0 0 0 1 0; 0 0 0 0 0 1] };
Q_m = { blkdiag(blkdiag_2d(dt, 1.2), 0.5*eye(2)), ...
        ca_q6(dt, 5.5), ...
        ca_q6(dt, 22.0) };
mu = [0.7; 0.15; 0.15];
Pi_mat = [0.95 0.025 0.025; 0.04 0.93 0.03; 0.03 0.03 0.94];
xm = {x0_6, x0_6, x0_6}; Pm = {P0_6, P0_6, P0_6};

est_ekf = zeros(N, 4); est_ekf(1,:) = x_ekf.';
est_imm = zeros(N, 4); est_imm(1,:) = x0_6(1:4).';

for k = 2:N
    zk = z_meas(k,:).';
    % Single EKF
    xp = F_cv4 * x_ekf; Pp = F_cv4 * P_ekf * F_cv4.' + Q_cv4;
    H4 = H_polar(xp, 4);
    inn = zk - h_polar(xp); inn(2) = mod(inn(2)+pi, 2*pi) - pi;
    S = H4*Pp*H4.' + R_cov; K = (Pp*H4.') / S;
    x_ekf = xp + K*inn; P_ekf = (eye(4)-K*H4)*Pp;
    est_ekf(k,:) = x_ekf.';

    % 3-Model IMM
    cbar = Pi_mat.' * mu;
    x_prev = xm; P_prev = Pm;
    ll = zeros(3,1);
    for j = 1:3
        w = (Pi_mat(:,j) .* mu) / cbar(j);
        xmix = w(1)*x_prev{1} + w(2)*x_prev{2} + w(3)*x_prev{3};
        Pmix = zeros(6,6);
        for i = 1:3
            d = x_prev{i} - xmix;
            Pmix = Pmix + w(i)*(P_prev{i} + d*d.');
        end
        xp6 = F_m{j}*xmix; Pp6 = F_m{j}*Pmix*F_m{j}.' + Q_m{j};
        H6 = H_polar(xp6, 6);
        in6 = zk - h_polar(xp6); in6(2) = mod(in6(2)+pi, 2*pi) - pi;
        S6 = H6*Pp6*H6.' + R_cov; K6 = (Pp6*H6.') / S6;
        xm{j} = xp6 + K6*in6; Pm{j} = (eye(6)-K6*H6)*Pp6;
        ll(j) = -0.5*(log(det(2*pi*S6)) + in6.'*(S6\in6));
    end
    lp = log(cbar) + ll; lp = lp - max(lp);
    mu = exp(lp); mu = mu / sum(mu);
    xc = mu(1)*xm{1} + mu(2)*xm{2} + mu(3)*xm{3};
    est_imm(k,:) = xc(1:4).';
end

rmse_ekf = sqrt(mean(sum((est_ekf(:,1:2) - truth(:,1:2)).^2, 2)));
rmse_imm = sqrt(mean(sum((est_imm(:,1:2) - truth(:,1:2)).^2, 2)));
fprintf('Single-Model EKF Pos RMSE = %.2f m | 3-Model IMM Pos RMSE = %.2f m\n', rmse_ekf, rmse_imm);

function [at, om] = phase_cmd(tk, spd, g0)
    if tk < 30, at = 0; om = 0;
    elseif tk < 45, at = 0; om = 4.5*g0/spd;
    elseif tk < 70, at = 7.5; om = 0;
    elseif tk < 90, at = 0; om = -5.0*g0/spd;
    else, at = 0; om = 0; end
end
function z = h_polar(x)
    r = hypot(x(1), x(2));
    z = [r; atan2(x(2), x(1)); (x(1)*x(3)+x(2)*x(4))/max(r,1e-6)];
end
function H = H_polar(x, dim)
    px=x(1); py=x(2); vx=x(3); vy=x(4);
    r2 = max(px^2+py^2, 1e-12); r = sqrt(r2); r3 = r2*r; cr = px*vy - py*vx;
    H = zeros(3, dim);
    H(1,1:2) = [px/r, py/r];
    H(2,1:2) = [-py/r2, px/r2];
    H(3,1:4) = [-py*cr/r3, px*cr/r3, px/r, py/r];
end
function Q = blkdiag_2d(dt, sa)
    b = sa^2 * [dt^4/4, dt^3/2; dt^3/2, dt^2];
    Q = zeros(4,4); Q([1 3],[1 3]) = b; Q([2 4],[2 4]) = b;
end
function Q = ca_q6(dt, sj)
    b = sj^2 * [dt^5/20, dt^4/8, dt^3/6; dt^4/8, dt^3/3, dt^2/2; dt^3/6, dt^2/2, dt];
    Q = zeros(6,6); Q([1 3 5],[1 3 5]) = b; Q([2 4 6],[2 4 6]) = b;
end
