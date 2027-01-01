import express from 'express';
import path from 'path';
import fs from 'fs';
import { createServer as createViteServer } from 'vite';
import {
  getMacroData,
  getManifest,
  ingestAsset,
  loadProcessedBars,
  removeCustomAsset,
  searchAssetsLive,
  validateSymbol,
} from './src/server/dataEngine.ts';
import {
  DEFAULT_EXPERIMENT_CONFIG,
  clearExperimentCaches,
  executeAndLogExperiment,
  getExperimentRegistry,
  runAblationSuite,
  runExactDeletionTest,
  runFullAnalysis,
  runSensitivityAnalysis,
  runSyntheticBenchmark,
} from './src/server/experiments.ts';
import { FEATURE_METADATA, computeFeatureMatrix, invalidateFeatureContext, runLookAheadAudit } from './src/server/features.ts';
import { addLiterature, deleteLiterature, getLiterature, searchLiteratureLive } from './src/server/literature.ts';
import { POINT_MODELS } from './src/server/models.ts';
import { METHOD_INFO } from './src/server/conformal.ts';
import { ensureDirs } from './src/server/storage.ts';
import { computePredictiveTrend, getLiveChartSeries, getLiveOverview } from './src/server/liveMarkets.ts';
import { runAiFinancialQuery } from './src/server/aiAnalytics.ts';
import { generateLatexSource, generateMarkdownSource, loadManuscriptData } from './src/server/manuscriptBuilder.ts';
import type { CalibrationMethodId, PointModelId } from './src/types/quant.ts';

ensureDirs();

const app = express();
app.use(express.json({ limit: '1mb' }));

// Health check
app.get('/api/health', (_req, res) => {
  res.json({ status: 'ok', assets: getManifest().length });
});

// Assets & Datasets
app.get('/api/assets', (_req, res) => {
  res.json({
    assets: getManifest(),
    macro: getMacroData(),
    featureMetadata: FEATURE_METADATA,
  });
});

app.get('/api/assets/search', async (req, res) => {
  try {
    const q = String(req.query.q ?? '').trim();
    if (!q) return res.json({ results: [] });
    const results = await searchAssetsLive(q);
    res.json({ results });
  } catch (err) {
    res.status(502).json({ error: err instanceof Error ? err.message : 'Search failed' });
  }
});

app.post('/api/assets/add', async (req, res) => {
  try {
    const rawSym = String(req.body?.symbol ?? '');
    const symbol = validateSymbol(rawSym);
    const name = typeof req.body?.name === 'string' ? req.body.name.slice(0, 100) : undefined;
    const sector = typeof req.body?.sector === 'string' ? req.body.sector.slice(0, 80) : undefined;
    const entry = await ingestAsset(symbol, { name, sector, assetClass: 'Custom', isCore: false });
    invalidateFeatureContext();
    clearExperimentCaches();
    res.status(201).json({ asset: entry });
  } catch (err) {
    res.status(400).json({ error: err instanceof Error ? err.message : 'Failed to ingest asset' });
  }
});

app.delete('/api/assets/:symbol', (req, res) => {
  try {
    const ok = removeCustomAsset(req.params.symbol);
    if (!ok) return res.status(400).json({ error: 'Core research assets cannot be removed or asset not found.' });
    invalidateFeatureContext();
    clearExperimentCaches();
    res.json({ removed: true });
  } catch (err) {
    res.status(400).json({ error: err instanceof Error ? err.message : 'Invalid symbol' });
  }
});

app.get('/api/assets/:symbol/history', (req, res) => {
  try {
    const sym = validateSymbol(req.params.symbol);
    const bars = loadProcessedBars(sym);
    if (bars.length === 0) return res.status(404).json({ error: `Asset ${sym} not found` });
    const start = String(req.query.start ?? '2010-01-01');
    const end = String(req.query.end ?? '2099-12-31');
    const filtered = bars.filter((b) => b.date >= start && b.date <= end);
    res.json({ symbol: sym, bars: filtered });
  } catch (err) {
    res.status(400).json({ error: err instanceof Error ? err.message : 'Invalid request' });
  }
});

app.get('/api/assets/:symbol/features', (req, res) => {
  try {
    const sym = validateSymbol(req.params.symbol);
    const bars = loadProcessedBars(sym);
    if (bars.length === 0) return res.status(404).json({ error: `Asset ${sym} not found` });
    const rows = computeFeatureMatrix(bars);
    const limit = Math.min(1200, Math.max(50, Number(req.query.limit ?? 300)));
    res.json({
      symbol: sym,
      metadata: FEATURE_METADATA,
      rows: rows.slice(-limit),
      totalRows: rows.length,
    });
  } catch (err) {
    res.status(400).json({ error: err instanceof Error ? err.message : 'Failed to compute features' });
  }
});

// Metadata: models & calibration methods
app.get('/api/methods', (_req, res) => {
  res.json({
    pointModels: POINT_MODELS,
    calibrationMethods: Object.entries(METHOD_INFO).map(([id, info]) => ({ id, ...info })),
    defaultConfig: DEFAULT_EXPERIMENT_CONFIG,
  });
});

// Main full quantitative analysis endpoint (walk-forward cached)
app.get('/api/analysis', (req, res) => {
  try {
    const symbol = validateSymbol(String(req.query.symbol ?? '^NSEI'));
    const coverage = Number(req.query.coverage ?? 0.9);
    const validCoverage = [0.8, 0.9, 0.95].includes(Number(coverage.toFixed(2))) ? Number(coverage.toFixed(2)) : 0.9;
    const predictorRaw = String(req.query.predictor ?? 'ridge');
    const predictor: PointModelId = ['zero', 'hist_mean', 'ols', 'ridge', 'rf', 'gbm'].includes(predictorRaw)
      ? (predictorRaw as PointModelId)
      : 'ridge';
    const windowSize = Number(req.query.windowSize ?? DEFAULT_EXPERIMENT_CONFIG.windowSize);
    const forgettingRate = Number(req.query.forgettingRate ?? DEFAULT_EXPERIMENT_CONFIG.forgettingRate);
    const poolingStrength = Number(req.query.poolingStrength ?? DEFAULT_EXPERIMENT_CONFIG.poolingStrength);
    const similarityBandwidth = Number(req.query.similarityBandwidth ?? DEFAULT_EXPERIMENT_CONFIG.similarityBandwidth);

    const data = runFullAnalysis({
      symbol,
      nominalCoverage: validCoverage,
      predictor,
      windowSize: Number.isFinite(windowSize) ? windowSize : 250,
      forgettingRate: Number.isFinite(forgettingRate) ? forgettingRate : 0.008,
      poolingStrength: Number.isFinite(poolingStrength) ? poolingStrength : 0.35,
      similarityBandwidth: Number.isFinite(similarityBandwidth) ? similarityBandwidth : 0.45,
    });
    res.json(data);
  } catch (err) {
    res.status(400).json({ error: err instanceof Error ? err.message : 'Analysis failed' });
  }
});

// Ablations
app.get('/api/ablations', (req, res) => {
  try {
    const symbol = validateSymbol(String(req.query.symbol ?? '^NSEI'));
    const coverage = Number(req.query.coverage ?? 0.9);
    const validCoverage = [0.8, 0.9, 0.95].includes(Number(coverage.toFixed(2))) ? Number(coverage.toFixed(2)) : 0.9;
    res.json({ symbol, coverage: validCoverage, ablations: runAblationSuite(symbol, validCoverage) });
  } catch (err) {
    res.status(400).json({ error: err instanceof Error ? err.message : 'Ablation failed' });
  }
});

// Sensitivity analysis
app.get('/api/sensitivity', (req, res) => {
  try {
    const symbol = validateSymbol(String(req.query.symbol ?? '^NSEI'));
    const coverage = Number(req.query.coverage ?? 0.9);
    const validCoverage = [0.8, 0.9, 0.95].includes(Number(coverage.toFixed(2))) ? Number(coverage.toFixed(2)) : 0.9;
    res.json({ symbol, coverage: validCoverage, points: runSensitivityAnalysis(symbol, validCoverage) });
  } catch (err) {
    res.status(400).json({ error: err instanceof Error ? err.message : 'Sensitivity analysis failed' });
  }
});

// Controlled synthetic shift benchmark
app.get('/api/synthetic', (req, res) => {
  try {
    const coverage = Number(req.query.coverage ?? 0.9);
    const validCoverage = [0.8, 0.9, 0.95].includes(Number(coverage.toFixed(2))) ? Number(coverage.toFixed(2)) : 0.9;
    res.json(runSyntheticBenchmark(validCoverage, 2027));
  } catch (err) {
    res.status(500).json({ error: err instanceof Error ? err.message : 'Synthetic benchmark failed' });
  }
});

// Exact Calibration Deletion Test
app.post('/api/calibration/deletion-test', (req, res) => {
  try {
    const symbol = validateSymbol(String(req.body?.symbol ?? '^NSEI'));
    const targetDate = String(req.body?.targetDate ?? '');
    const deleteDate = String(req.body?.deleteDate ?? '');
    const coverage = Number(req.body?.nominalCoverage ?? 0.9);
    if (!/^\d{4}-\d{2}-\d{2}$/.test(deleteDate)) {
      return res.status(400).json({ error: 'Valid YYYY-MM-DD deleteDate is required.' });
    }
    const result = runExactDeletionTest(symbol, targetDate, deleteDate, coverage);
    res.json(result);
  } catch (err) {
    res.status(400).json({ error: err instanceof Error ? err.message : 'Deletion test failed' });
  }
});

// Automated look-ahead leakage audit
app.get('/api/validation/audit', (req, res) => {
  try {
    const symbol = validateSymbol(String(req.query.symbol ?? '^NSEI'));
    res.json(runLookAheadAudit(symbol));
  } catch (err) {
    res.status(400).json({ error: err instanceof Error ? err.message : 'Leakage audit failed' });
  }
});

// Experiments registry & execution
app.get('/api/experiments', (_req, res) => {
  res.json({ experiments: getExperimentRegistry() });
});

app.post('/api/experiments/run', (req, res) => {
  try {
    const body = req.body ?? {};
    const methods = Array.isArray(body.methods)
      ? body.methods.filter((m: string) => ['scp', 'rwcp', 'lscp', 'aci', 'cqr', 'rapcp'].includes(m))
      : DEFAULT_EXPERIMENT_CONFIG.methods;
    const record = executeAndLogExperiment(
      {
        symbol: body.symbol,
        trainEnd: typeof body.trainEnd === 'string' ? body.trainEnd : DEFAULT_EXPERIMENT_CONFIG.trainEnd,
        valEnd: typeof body.valEnd === 'string' ? body.valEnd : DEFAULT_EXPERIMENT_CONFIG.valEnd,
        predictor: ['zero', 'hist_mean', 'ols', 'ridge', 'rf', 'gbm'].includes(body.predictor)
          ? (body.predictor as PointModelId)
          : 'ridge',
        methods: methods as CalibrationMethodId[],
        nominalCoverage: Number(body.nominalCoverage ?? 0.9),
        windowSize: Number(body.windowSize ?? 250),
        forgettingRate: Number(body.forgettingRate ?? 0.008),
        driftKappa: Number(body.driftKappa ?? 2.5),
        poolingStrength: Number(body.poolingStrength ?? 0.35),
        similarityBandwidth: Number(body.similarityBandwidth ?? 0.45),
        minEffectiveN: Number(body.minEffectiveN ?? 45),
        feedbackGamma: Number(body.feedbackGamma ?? 0.015),
        enableFeedback: Boolean(body.enableFeedback ?? true),
        enablePooling: Boolean(body.enablePooling ?? true),
        enableRegimeWeight: Boolean(body.enableRegimeWeight ?? true),
        enableLocalScale: Boolean(body.enableLocalScale ?? true),
        enableForgetting: Boolean(body.enableForgetting ?? true),
        seed: Number(body.seed ?? 42),
      },
      'live_run'
    );
    res.status(201).json({ experiment: record });
  } catch (err) {
    res.status(400).json({ error: err instanceof Error ? err.message : 'Experiment failed' });
  }
});

// Literature database + live OpenAlex/arXiv Search & Add
app.get('/api/literature', (_req, res) => {
  res.json({ papers: getLiterature() });
});

app.get('/api/literature/search', async (req, res) => {
  try {
    const q = String(req.query.q ?? '').trim();
    if (!q) return res.json({ results: [] });
    const results = await searchLiteratureLive(q);
    res.json({ results });
  } catch (err) {
    res.status(502).json({ error: err instanceof Error ? err.message : 'Literature search failed' });
  }
});

app.post('/api/literature/add', (req, res) => {
  try {
    const b = req.body ?? {};
    if (!b.title || typeof b.title !== 'string') {
      return res.status(400).json({ error: 'Paper title is required.' });
    }
    const url = typeof b.url === 'string' && /^https?:\/\//i.test(b.url) ? b.url : 'https://openalex.org';
    const paper = addLiterature({
      title: b.title.slice(0, 300),
      authors: Array.isArray(b.authors) ? b.authors.map(String).slice(0, 10) : ['Unknown'],
      year: Number(b.year) || new Date().getFullYear(),
      venue: String(b.venue || 'Indexed Preprint').slice(0, 160),
      doi: typeof b.doi === 'string' ? b.doi.slice(0, 120) : undefined,
      url,
      topic: String(b.topic || 'Quantitative Finance').slice(0, 100),
      source: ['OpenAlex', 'arXiv', 'Crossref', 'Publisher'].includes(b.source) ? b.source : 'OpenAlex',
      methodology: String(b.methodology || 'Verified external reference.').slice(0, 400),
      contribution: String(b.contribution || 'Added via live scholarly search.').slice(0, 400),
      dataset: String(b.dataset || 'Refer to source paper.').slice(0, 200),
      limitations: String(b.limitations || 'Review methodology in source PDF.').slice(0, 300),
      relevance: String(b.relevance || 'User-curated research reference.').slice(0, 300),
      citationCount: typeof b.citationCount === 'number' ? b.citationCount : undefined,
    });
    res.status(201).json({ paper });
  } catch (err) {
    res.status(400).json({ error: err instanceof Error ? err.message : 'Failed to add reference' });
  }
});

app.delete('/api/literature/:id', (req, res) => {
  const ok = deleteLiterature(req.params.id);
  if (!ok) return res.status(400).json({ error: 'Core bibliography entries cannot be deleted or ID not found.' });
  res.json({ deleted: true });
});

// Portable CSV export for calibration metrics
app.get('/api/export/metrics.csv', (req, res) => {
  try {
    const symbol = validateSymbol(String(req.query.symbol ?? '^NSEI'));
    const coverage = Number(req.query.coverage ?? 0.9);
    const data = runFullAnalysis({ symbol, nominalCoverage: coverage });
    const header = 'method,nominal_coverage,empirical_coverage,coverage_gap,mean_width,median_width,interval_score,high_vol_coverage,post_shift_coverage,max_consec_misses,avg_recovery_days,n_test';
    const lines = data.calibrationMetrics.map((m) =>
      [
        `"${m.name}"`,
        m.nominalCoverage.toFixed(2),
        m.empiricalCoverage.toFixed(5),
        m.coverageGap.toFixed(5),
        m.meanWidth.toFixed(6),
        m.medianWidth.toFixed(6),
        m.intervalScore.toFixed(6),
        m.byRegime['High Vol'].coverage.toFixed(5),
        m.postShiftCoverage.toFixed(5),
        m.maxConsecutiveMisses,
        m.avgRecoveryDays.toFixed(2),
        m.nTest,
      ].join(',')
    );
    res.setHeader('Content-Type', 'text/csv; charset=utf-8');
    res.setHeader('Content-Disposition', `attachment; filename="conformal_metrics_${symbol.replace(/[^A-Z0-9]/g, '')}_${Math.round(coverage * 100)}.csv"`);
    res.send([header, ...lines].join('\n'));
  } catch (err) {
    res.status(400).json({ error: err instanceof Error ? err.message : 'Export failed' });
  }
});

// Live Real-Time Market APIs (Stocks, Indices, Crypto, Currency FX)
app.get('/api/live/overview', async (req, res) => {
  try {
    const force = req.query.refresh === '1';
    const data = await getLiveOverview(force);
    res.json(data);
  } catch (err) {
    res.status(502).json({ error: err instanceof Error ? err.message : 'Failed to fetch live markets' });
  }
});

app.get('/api/live/chart', async (req, res) => {
  try {
    const symbol = validateSymbol(String(req.query.symbol ?? '^NSEI'));
    const range = String(req.query.range ?? '1mo');
    const data = await getLiveChartSeries(symbol, range);
    res.json(data);
  } catch (err) {
    res.status(400).json({ error: err instanceof Error ? err.message : 'Failed to fetch live chart series' });
  }
});

app.get('/api/live/predict', async (req, res) => {
  try {
    const symbol = validateSymbol(String(req.query.symbol ?? '^NSEI'));
    const horizon = Number(req.query.horizon ?? 15);
    const data = await computePredictiveTrend(symbol, Number.isFinite(horizon) ? horizon : 15);
    res.json(data);
  } catch (err) {
    res.status(400).json({ error: err instanceof Error ? err.message : 'Failed to compute predictive trend' });
  }
});

// AI-Powered Natural Language Financial Search & Predictive Chart Engine
app.post('/api/ai/query', async (req, res) => {
  try {
    const query = String(req.body?.query ?? '').trim();
    if (!query) return res.status(400).json({ error: 'Query text is required.' });
    const result = await runAiFinancialQuery(query);
    res.json(result);
  } catch (err) {
    const msg = err instanceof Error ? err.message : 'AI analytics query failed';
    const status = /GEMINI_API_KEY|API_KEY_INVALID|403/.test(msg) ? 503 : 500;
    res.status(status).json({ error: msg });
  }
});

// Publication Manuscript Data & Exports (LaTeX .tex / Markdown .md)
app.get('/api/manuscript', (_req, res) => {
  const data = loadManuscriptData();
  if (!data) return res.status(404).json({ error: 'Manuscript dataset not generated yet.' });
  res.json(data);
});

app.get('/api/export/manuscript.tex', (req, res) => {
  const data = loadManuscriptData();
  if (!data) return res.status(404).json({ error: 'Manuscript dataset not generated yet.' });
  const author = String(req.query.author ?? 'Author Name').slice(0, 120);
  const affiliation = String(req.query.affiliation ?? 'Department of Quantitative Finance').slice(0, 160);
  res.setHeader('Content-Type', 'application/x-tex; charset=utf-8');
  res.setHeader('Content-Disposition', 'attachment; filename="RAP_CP_Manuscript.tex"');
  res.send(generateLatexSource(data, author, affiliation));
});

app.get('/api/export/manuscript.md', (req, res) => {
  const data = loadManuscriptData();
  if (!data) return res.status(404).json({ error: 'Manuscript dataset not generated yet.' });
  const author = String(req.query.author ?? 'Author Name').slice(0, 120);
  const affiliation = String(req.query.affiliation ?? 'Department of Quantitative Finance').slice(0, 160);
  res.setHeader('Content-Type', 'text/markdown; charset=utf-8');
  res.setHeader('Content-Disposition', 'attachment; filename="RAP_CP_Manuscript.md"');
  res.send(generateMarkdownSource(data, author, affiliation));
});

// Serve Vite in dev, or dist/ in production
async function startServer() {
  const isProd = process.env.NODE_ENV === 'production' && fs.existsSync(path.resolve('dist/index.html'));
  if (!isProd) {
    const vite = await createViteServer({
      server: { middlewareMode: true },
      appType: 'spa',
    });
    app.use(vite.middlewares);
  } else {
    const distDir = path.resolve('dist');
    app.use(express.static(distDir));
    app.get('*', (_req, res) => {
      res.sendFile(path.join(distDir, 'index.html'));
    });
  }

  const port = Number(process.env.PORT ?? 3000);
  app.listen(port, '0.0.0.0', () => {
    console.log(`Conformal Finance Lab listening on http://localhost:${port}`);
  });
}

startServer().catch((err) => {
  console.error('Failed to start server:', err);
  process.exit(1);
});
