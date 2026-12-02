function paper_figures(which)
%PAPER_FIGURES  Result figures of the manuscript (Figs. 3-6), drawn in MATLAB.
%   paper_figures        draws all four; paper_figures([3 5]) draws Figs. 3 and 5.
%   The arrays come from results/matlab/fig*.mat, written by experiments/matlab_figdata.py from the stored
%   results, so no simulation or fit runs here. Output: results/matlab/<name>.pdf (vector, used by the paper)
%   and <name>.png (preview).
%   Rules (APS style basics and the authors' choices, 2026-12-01):
%   - drawn at the print width (REVTeX reprint: column 246 pt, text 510 pt) and included at scale 1;
%   - every text in Times New Roman at 9 pt, so capitals and numerals are about 2.1 mm high (APS: >= 2 mm);
%     variables in italic with the TeX interpreter, and a true minus sign (U+2212) in labels and log ticks;
%   - every text and the axes in black, grey only for reference lines;
%   - filled symbols of at least 1 mm, lines of at least 0.5 pt.
if nargin < 1, which = 3:6; end
S = figstyle(fullfile(fileparts(mfilename('fullpath')), '..', '..', 'results', 'matlab'));
for k = which
    switch k
        case 3, fig3(S);
        case 4, fig4(S);
        case 5, fig5(S);
        case 6, fig6(S);
    end
end
end

% ------------------------------------------------------------------------------------------------------------
function fig3(S)
% Fig. 3: charge classification on the N = 6 chain (rows: observables, columns: imperfections).
d = loaddata(S, 'fig3_charge_classification.mat');
[fig, tl] = newfig(S.TEXT_W, 4.9, 3, 3);
rowname = {'{\itO}_0 ({\itq} = 0)', '{\itO}_1 (|{\itq}| = 1)', '{\itO}_2 (|{\itq}| = 2)'};
G = S.G;
glab = arrayfun(@(g) gammalabel(g, G), d.gammas(:)', 'UniformOutput', false);
hleg = gobjects(0);
for r = 1:3
    for c = 1:3
        ax = nexttile(tl);
        styleax(ax, S);
        if d.reach(r, c)
            ax.YScale = 'log';
            h = gobjects(1, numel(d.gammas) + 1);
            for g = 1:numel(d.gammas)
                h(g) = plot(ax, d.T, squeeze(d.delta(r, c, g, :)), '-', 'Color', S.ORD(g, :), 'LineWidth', 1.0);
            end
            h(end) = plot(ax, d.T, squeeze(d.bound(r, c, :)), '--', 'Color', S.ORD(end, :), 'LineWidth', 1.1);
            % a wider margin below the deepest dip keeps the curves clear of the label in the lower right corner
            logy(ax, [reshape(d.delta(r, c, :, :), 1, []), reshape(d.bound(r, c, :), 1, [])], 0.24);
            txt(ax, S, 0.98, 0.04, ['bound: ', strtrim(d.bound_name{r, c})], 'right', 'bottom');
            if isempty(hleg), hleg = h; end
        else
            txt(ax, S, 0.5, 0.5, {'exactly 0', '(charge selection rule:', 'this charge is unreachable)'}, ...
                'center', 'middle');
            ax.YTick = [];
            ax.YGrid = 'off';
        end
        xlim(ax, [0 20]);
        ax.XTick = 0:5:20;
        if r < 3
            ax.XTickLabel = {};
        else
            lab(ax, S, 'x', '{\itt} (1/{\itJ}_0)');
        end
        % The title starts with the italic variable: MATLAB places a font run after the rounded width of the
        % text before it, so after a long roman run the italic q could land up to 1.5 pt early (the bar and q
        % of "imperfection, |q| = 2" overlapped, 2026-12-02). The space inside the italic run absorbs the rest.
        if r == 1, lab(ax, S, 't', ['{\itq }= ', chargelabel(d.imp_charge(c), G), ' imperfections']); end
        if c == 1, lab(ax, S, 'y', {rowname{r}, ['|', G.Delta, G.lang, '{\itO}', G.rang, '|']}); end
    end
end
lg = leg(hleg(1).Parent, S, hleg, [glab, {['proven bound, ', glab{end}]}], 'north', numel(hleg));
lg.Layout.Tile = 'north';
save_fig(fig, S, 'e1_charge_classification');
end

% ------------------------------------------------------------------------------------------------------------
function fig4(S)
% Fig. 4: symmetry-breaking and symmetric imperfections (transverse field, flips, x dephasing).
d = loaddata(S, 'fig4_symmetry_classes.mat');
[fig, tl] = newfig(S.TEXT_W, 2.25, 1, 3);
G = S.G;
names = {'transverse field', 'symmetric flips', '{\itx} dephasing'};
short = {'field', 'flips', '{\itx} deph.'};
remlab = 'remainder ({\itm_s})';
mk = {'o', 's', '^'};

ax = nexttile(tl);                                                   % (a) leakage against time
styleax(ax, S);
ax.YScale = 'log';
ls = {'-', '-', '--'};
h = gobjects(1, 4);
for k = 1:3
    h(k) = plot(ax, d.Ta, d.leak_a(k, :), ls{k}, 'Color', S.CAT(k, :), 'LineWidth', 1.2);
end
h(4) = plot(ax, d.Ta, d.bound_a, '--', 'Color', S.MUTED, 'LineWidth', 1.0);
xlim(ax, [0 20]);
ylim(ax, [1e-9 3]);
logticks(ax, -8:2:0);
txt(ax, S, 0.03, 0.995, 'flips and {\itx} dephasing coincide', 'left', 'top');   % free band above the curves
lab(ax, S, 'x', '{\itt} (1/{\itJ}_0)');
lab(ax, S, 't', ['(a) leakage {\itP}({\itS^z} ', G.neq, ' 0)']);
leg(ax, S, h, [names, {'Theorem 6 bound'}], 'southeast', 1);

ax = nexttile(tl);                                                   % (b) dependence on gamma_c at t = 10/J0
styleax(ax, S);
set(ax, 'XScale', 'log', 'YScale', 'log', 'XMinorTick', 'off', 'YMinorTick', 'off');
h = gobjects(1, 4);
for k = 1:3
    h(k) = plot(ax, d.pos, d.leak_b(k, :), ['-', mk{k}], 'Color', S.CAT(k, :), 'MarkerFaceColor', S.CAT(k, :), ...
        'MarkerSize', 4.5, 'LineWidth', 1.2);
end
h(4) = plot(ax, d.pos, d.rem_b, ':v', 'Color', S.CAT(3, :), 'MarkerFaceColor', S.CAT(3, :), ...
    'MarkerSize', 4.5, 'LineWidth', 1.2);                            % filled: APS avoids small open symbols
ax.XTick = d.pos;
ax.XTickLabel = arrayfun(@(g) sprintf('%g', g), d.pos, 'UniformOutput', false);
xlim(ax, [0.2 5]);
ylim(ax, [1e-13 0.2]);                                               % room for the legend below the last point
logticks(ax, -12:2:-2);
lab(ax, S, 'x', ['{\it', G.gamma, '_c} ({\itJ}_0)']);
lab(ax, S, 'y', ['|', G.Delta, G.lang, '{\itO}', G.rang, '|']);    % leakage or m_s, as in Fig. 3 (2026-12-02)
lab(ax, S, 't', sprintf('(b) {\\itt} = %g/{\\itJ}_0', d.tcheck));
leg(ax, S, h, [short, {remlab}], 'southwest', 2);

ax = nexttile(tl);                                                   % (c) Delta(2 kappa)/Delta(kappa)
styleax(ax, S);
x0 = 0:numel(d.gammas) - 1;
yline(ax, [2 4], '--', 'Color', S.MUTED, 'LineWidth', 0.6, 'Alpha', 1, 'HandleVisibility', 'off');
h = gobjects(1, 4);
for k = 1:3
    h(k) = plot(ax, x0 + (k - 1 - 1.5) * 0.12, d.ratio(k, :), mk{k}, 'Color', S.CAT(k, :), ...
        'MarkerFaceColor', S.CAT(k, :), 'MarkerSize', 4.5, 'LineStyle', 'none');
end
h(4) = plot(ax, x0 + 1.5 * 0.12, d.ratio_rem, 'v', 'Color', S.CAT(3, :), 'MarkerFaceColor', S.CAT(3, :), ...
    'MarkerSize', 4.5, 'LineStyle', 'none');
ax.XTick = x0;
ax.XTickLabel = arrayfun(@(g) sprintf('%g', g), d.gammas, 'UniformOutput', false);
xlim(ax, [-0.5, numel(d.gammas) - 0.5]);
ylim(ax, [1.5 4.5]);
lab(ax, S, 'x', ['{\it', G.gamma, '_c} ({\itJ}_0)']);
lab(ax, S, 'y', [G.Delta, '(2{\it', G.kappa, '})/', G.Delta, '({\it', G.kappa, '})']);
lab(ax, S, 't', '(c) order of the response');
lg = leg(ax, S, h, [short, {remlab}], 'none', 2);
center_legend(lg, ax);
save_fig(fig, S, 'e8_symmetry_classes');
end

% ------------------------------------------------------------------------------------------------------------
function fig5(S)
% Fig. 5: model selection for the ten-ion data, panels (a) and (b) of the printed figure.
d = loaddata(S, 'fig5_model_selection.mat');
[fig, tl] = newfig(S.TEXT_W, 2.55, 1, 2);
vcol = [S.ORD(1, :); S.ORD(2, :); S.ORD(3, :); S.CAT(2, :); S.CAT(3, :); S.ORD(4, :); S.MUTED];
vmk = {'o', 's', 'd', '^', 'v', 'p', '+'};
vms = [4.5 4.5 4.5 4.5 4.5 6.5 5];
sp = char([8194 8194]);                                              % two en spaces between charge and class
classtext = containers.Map( ...
    {'q=0  Z_i', 'q=0  Z_iZ_j', 'q=0  flip-flop', 'q=±1  X_i, Y_i', 'q=±1  XZ-type', 'q=±2  pair'}, ...
    {['{\itq} = 0', sp, '{\itZ_i}'], ['{\itq} = 0', sp, '{\itZ_iZ_j}'], ['{\itq} = 0', sp, 'flip-flop'], ...
     ['{\itq} = ', S.G.pm, '1', sp, '{\itX_i}, {\itY_i}'], ['{\itq} = ', S.G.pm, '1', sp, '{\itXZ}-type'], ...
     ['{\itq} = ', S.G.pm, '2', sp, 'pair']});

ax = nexttile(tl);                                                   % (a) validation by charge class
styleax(ax, S);
nc = numel(d.sem);
h = gobjects(1, numel(d.variants) + 1);
for j = 1:numel(d.variants)
    face = vcol(j, :);
    lw = 0.6;
    if strcmp(vmk{j}, '+'), face = 'none'; lw = 1.6; end
    h(j) = plot(ax, d.rms(:, j), (0:nc - 1) + 0.09 * (j - 4), vmk{j}, 'Color', vcol(j, :), ...
        'MarkerFaceColor', face, 'MarkerSize', vms(j), 'LineWidth', lw, 'LineStyle', 'none');
end
h(end) = plot(ax, d.sem, 0:nc - 1, '|', 'Color', S.INK, 'MarkerSize', 9, 'LineWidth', 1.5, 'LineStyle', 'none');
ax.YDir = 'reverse';
ax.YTick = 0:nc - 1;
ax.YTickLabel = cellfun(@(n) classtext(n), d.classes, 'UniformOutput', false);
ylim(ax, [-0.5, nc - 0.5]);
xlim(ax, [0 0.175]);
ax.XTick = 0:0.05:0.15;
ax.XTickLabelRotation = 0;
lab(ax, S, 'x', ['out-of-sample rms error, 5 < {\itt} ', S.G.leq, ' 10 ms']);
lab(ax, S, 't', '(a) validation by charge class');
leg(ax, S, h, [d.variants, {'statistical error'}], 'southeast', 2);

ax = nexttile(tl);                                                   % (b) nearest-neighbour flip-flop
styleax(ax, S);
shade = 1 - 0.08 * (1 - S.MUTED);                                    % the learning window, MUTED at 8 percent
patch(ax, [0 d.window d.window 0], [0.1 0.1 0.6 0.6], shade, 'EdgeColor', 'none', 'HandleVisibility', 'off');
vb = [S.ORD(1, :); S.ORD(2, :); S.CAT(2, :)];
ls = {'-', '--'};
h = gobjects(1, 4);
for s = 1:2
    hd = plot(ax, d.times, d.ff_data(s, :), 'o', 'Color', S.INK, 'MarkerFaceColor', S.INK, 'MarkerSize', 3.5, ...
        'LineStyle', 'none');
    for v = 1:3
        hv = plot(ax, d.times, squeeze(d.ff_pred(v, s, :)), ls{s}, 'Color', vb(v, :), 'LineWidth', 1.1);
        if s == 1, h(v + 1) = hv; end
    end
    if s == 1, h(1) = hd; end
end
xlim(ax, [-0.4 10.4]);
ylim(ax, [0.15 0.56]);
ax.XTick = 0:2:10;
ax.YTick = 0.2:0.1:0.5;
lab(ax, S, 'x', '{\itt} (ms)');
lab(ax, S, 't', '(b) flip-flop ({\itXX} + {\itYY})/2, {\itq} = 0');
leg(ax, S, h, [{'data'}, d.variants_b], 'southwest', 1);
save_fig(fig, S, 'e11_model_selection');
end

% ------------------------------------------------------------------------------------------------------------
function fig6(S)
% Fig. 6 (one column): charge dependence of collective dephasing in the Mpemba dephasing data.
d = loaddata(S, 'fig6_charge_dependence.mat');
fig = figure('Visible', 'off', 'Color', 'w', 'Units', 'inches', 'Position', [1 1 S.COL_W 4.3]);
tl = tiledlayout(fig, 43, 1, 'TileSpacing', 'compact', 'Padding', 'tight');
inset(tl, S.COL_W, 4.3);
col = [S.INK; S.CAT(2, :); S.CAT(3, :)];
mk = {'d', 's', '^'};
ms = [4 3.6 4];                                                      % filled symbols of at least 1 mm
minus = char(8722);

ax = nexttile(tl, 1, [23 1]);                                        % (a) -ln W_q against -ln W_1
styleax(ax, S);
kmax = max(d.kappa(:));
h = gobjects(1, 3);
for a = 1:size(d.kappa, 1)
    for k = 1:3
        hk = plot(ax, d.kappa(a, :), squeeze(d.y(a, k, :)), mk{k}, 'Color', col(k, :), ...
            'MarkerFaceColor', col(k, :), 'MarkerSize', ms(k), 'LineWidth', 0.6, 'LineStyle', 'none');
        if a == size(d.kappa, 1), h(k) = hk; end
    end
end
kk = linspace(0, 1.05 * kmax, 20);
for k = 1:3
    plot(ax, kk, d.collective(k) * kk, '--', 'Color', col(k, :), 'LineWidth', 0.9);
end
for slope = d.independent(:)'
    plot(ax, kk, slope * kk, ':', 'Color', S.MUTED, 'LineWidth', 1.0);
end
xlim(ax, [0, 1.05 * kmax]);
ylim(ax, [-0.3 4.6]);
lab(ax, S, 'x', [minus, 'ln {\itW}_1']);
lab(ax, S, 'y', [minus, 'ln {\itW_q}']);
lab(ax, S, 't', '(a)');
ax.TitleHorizontalAlignment = 'left';
leg(ax, S, h, arrayfun(@(q) sprintf('charge %d', q), d.q, 'UniformOutput', false), 'northwest', 1);

ax = nexttile(tl, 24, [20 1]);                                       % (b) fitted exponent ratios r_q
styleax(ax, S);
x = 0:size(d.r, 1) - 1;
for k = 1:3
    yline(ax, d.collective(k), '--', 'Color', col(k, :), 'LineWidth', 0.9, 'Alpha', 1);
end
yline(ax, d.independent, ':', 'Color', S.MUTED, 'LineWidth', 1.0, 'Alpha', 1);
for k = 1:3
    errorbar(ax, x + 0.18 * (k - 2), d.r(:, k), d.err(:, k), mk{k}, 'Color', col(k, :), ...
        'MarkerFaceColor', col(k, :), 'MarkerSize', ms(k), 'CapSize', 2.5, 'LineWidth', 0.9, 'LineStyle', 'none');
end
ax.XTick = x;
ax.XTickLabel = arrayfun(@(a) sprintf('%g{\\it%s}', a, S.G.pi), d.tilt_pi, 'UniformOutput', false);
xlim(ax, [-0.5, numel(x) - 0.5]);
ylim(ax, [-1 13]);
ax.YTick = 0:2:12;
lab(ax, S, 'x', 'tilt angle');
lab(ax, S, 'y', 'exponent ratio{\it r_q}');                        % space inside the italic run (see fig3)
lab(ax, S, 't', '(b)');
ax.TitleHorizontalAlignment = 'left';
save_fig(fig, S, 'e32_charge_dependence');
end

% ------------------------------------------------------------------------------------------------------------
function S = figstyle(outdir)
% Colours of experiments/common.py (validated palette), font, print widths and the output folder.
hex = @(h) sscanf(h(2:end), '%2x%2x%2x', [1 3]) / 255;
S.ORD = [hex('#86b6ef'); hex('#3987e5'); hex('#1c5cab'); hex('#0d366b')];   % ordered sweeps
S.CAT = [hex('#2a78d6'); hex('#eb6834'); hex('#1baf7a')];                   % distinct entities
S.INK = hex('#0b0b0b');                                                    % near-black data marks
S.MUTED = hex('#52514e');                                                  % grey reference lines, never text
S.GRID = hex('#e4e3df');
S.TEXT = [0 0 0];                                                          % every text and the axes: black
S.FONT = 'Times New Roman';
S.SIZE = 9;                                                                % pt; capitals and numerals ~2.1 mm
% Symbols as Unicode characters, so that they come from Times New Roman: the TeX names (\gamma, \neq, ...)
% would be drawn in MATLAB's own Computer Modern fonts or in a system fallback font. Times New Roman has no
% angle brackets, so they come from Cambria Math, whose design matches Times.
S.G = struct('gamma', char(947), 'kappa', char(954), 'pi', char(960), 'Delta', char(916), ...
    'neq', char(8800), 'leq', char(8804), 'pm', char(177), 'minus', char(8722), ...
    'lang', ['{\fontname{Cambria Math}', char(10216), '}'], 'rang', ['{\fontname{Cambria Math}', char(10217), '}']);
S.TEXT_W = 510 / 72;                                                       % inches
S.COL_W = 246 / 72;
S.dir = outdir;
end

function d = loaddata(S, name)
% Arrays from results/matlab; integer arrays (charges, slopes) become double so that they mix with data.
d = load(fullfile(S.dir, name));
for f = fieldnames(d)'
    if isinteger(d.(f{1})), d.(f{1}) = double(d.(f{1})); end
end
end

function [fig, tl] = newfig(w, h, rows, cols)
fig = figure('Visible', 'off', 'Color', 'w', 'Units', 'inches', 'Position', [1 1 w h]);
tl = tiledlayout(fig, rows, cols, 'TileSpacing', 'compact', 'Padding', 'tight');
inset(tl, w, h);
end

function inset(tl, w, h)
% 4 pt of white at the sides and 3 pt at top and bottom: the tight layout can place tick labels a little
% beyond the figure edge, where the vector export clips them.
tl.Units = 'normalized';
tl.OuterPosition = [4 / (72 * w), 3 / (72 * h), 1 - 8 / (72 * w), 1 - 6 / (72 * h)];
end

function styleax(ax, S)
% All text 9 pt Times New Roman in black, thin black axes, light grid, no top or right spine.
set(ax, 'FontName', S.FONT, 'FontSize', S.SIZE, 'TickLabelInterpreter', 'tex', 'LabelFontSizeMultiplier', 1, ...
    'TitleFontSizeMultiplier', 1, 'TitleFontWeight', 'normal', 'XColor', S.TEXT, 'YColor', S.TEXT, ...
    'LineWidth', 0.6, 'Box', 'off', 'TickDir', 'out', 'TickLength', [0.012 0.02], 'XGrid', 'on', ...
    'YGrid', 'on', 'GridColor', S.GRID, 'GridAlpha', 1, 'XMinorGrid', 'off', 'YMinorGrid', 'off', ...
    'Layer', 'bottom');
if isprop(ax, 'GridLineWidth'), ax.GridLineWidth = 0.5; end
hold(ax, 'on');
end

function logy(ax, v, low)
% Log autoscale as in matplotlib: a margin of 5 percent of the log range (below: the fraction low), a tick at
% every decade (every second decade beyond five decades, every third beyond ten).
if nargin < 3, low = 0.05; end
v = v(isfinite(v) & v > 0);
L = log10([min(v), max(v)]);
L = L + [-low, 0.05] * diff(L);
ylim(ax, 10 .^ L);
k = ceil(L(1)):floor(L(2));
step = 1 + (numel(k) > 5) + (numel(k) > 10);
kk = k(mod(k, step) == 0);
if numel(kk) < 2, kk = k; end
logticks(ax, kk);
end

function logticks(ax, k)
% Decade ticks 10^k labelled with a true minus sign (the TeX interpreter would print a hyphen).
ax.YTick = 10 .^ k;
ax.YTickLabel = arrayfun(@(e) ['10^{', strrep(sprintf('%d', e), '-', char(8722)), '}'], k, ...
    'UniformOutput', false);
end

function lab(ax, S, which, str)
args = {'Interpreter', 'tex', 'FontName', S.FONT, 'FontSize', S.SIZE, 'Color', S.TEXT};
switch which
    case 'x', xlabel(ax, str, args{:});
    case 'y', ylabel(ax, str, args{:});
    case 't', title(ax, str, args{:}, 'FontWeight', 'normal');
end
end

function t = txt(ax, S, x, y, str, ha, va)
t = text(ax, x, y, str, 'Units', 'normalized', 'Interpreter', 'tex', 'FontName', S.FONT, 'FontSize', S.SIZE, ...
    'Color', S.TEXT, 'HorizontalAlignment', ha, 'VerticalAlignment', va);
end

function lg = leg(ax, S, h, labels, loc, ncol)
lg = legend(ax, h, labels, 'Interpreter', 'tex', 'FontName', S.FONT, 'FontSize', S.SIZE, 'Box', 'off', ...
    'NumColumns', ncol, 'AutoUpdate', 'off', 'TextColor', S.TEXT);
if ~strcmp(loc, 'none'), lg.Location = loc; end
lg.ItemTokenSize = [16 8];
end

function center_legend(lg, ax)
drawnow;
lg.Units = 'normalized';
ax.Units = 'normalized';
p = ax.InnerPosition;
w = lg.Position(3);
hh = lg.Position(4);
lg.Position = [p(1) + (p(3) - w) / 2, p(2) + (p(4) - hh) / 2, w, hh];
end

function s = gammalabel(g, G)
if g == 0
    s = ['{\it', G.gamma, '_c} = 0'];
else
    s = sprintf('{\\it%s_c} = %g{\\itJ}_0', G.gamma, g);
end
end

function s = chargelabel(q, G)
% "0" or "±q" for the charge of a column of Fig. 3
if q == 0
    s = '0';
else
    s = [G.pm, sprintf('%d', q)];
end
end

function save_fig(fig, S, name)
drawnow;
% Padding 'figure' keeps the whole figure, so the PDF is exactly the print width and is included at scale 1.
exportgraphics(fig, fullfile(S.dir, [name, '.pdf']), 'ContentType', 'vector', 'BackgroundColor', 'white', ...
    'Padding', 'figure');
exportgraphics(fig, fullfile(S.dir, [name, '.png']), 'Resolution', 300, 'BackgroundColor', 'white', ...
    'Padding', 'figure');
close(fig);
fprintf('%s\n', fullfile(S.dir, [name, '.pdf']));
end
