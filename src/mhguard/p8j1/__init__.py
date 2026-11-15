"""P8J1 joint-search implementation layer (Phase A, engineering).

Built on ``mhguard.view_v2`` (canonical -> AgentRoundGraphViewV2 -> MHGuardAdapterV2 input).
Modules: ``cells`` (96-cell registry and CellConfig), ``model`` (P8J1 MH model: phi, MEAN/SET
pooling, R0/R1 FiLM, self/out/in/global readouts, CONCAT/GATE fusion, g_theta, projector),
``corruption`` (GAUSS/ROLE/PAIR/CONTEXT/GROUP/MIX on the source view), ``losses`` (L0/L1/L2 with
strict SupCon accounting, paired-rank, geometry), then the operations, scorer, OOF, comparator
and ablation modules. Nothing here is a fit toward the P8 quota; every numeric value that the
missing ``numeric_portfolios.json`` must supply is marked ENGINEERING_PLACEHOLDER.
"""
