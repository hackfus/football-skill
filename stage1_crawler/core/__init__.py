"""
足球分析工具 - 核心模块
"""
from .fetcher import fetch, fetch_bytes, FetchError
from .match_list import (
    MatchInfo, fetch_match_list, parse_match_list, fetch_match_list_with_meta,
    select_active_matches, ACTIVE_STATE_NAMES,
    STATE_FINISHED, STATE_NOT_STARTED, STATE_FIRST_HALF, STATE_SECOND_HALF,
    STATE_HALF_TIME, STATE_EXTRA_TIME, STATE_PENALTY, STATE_ESTIMATED_RUNNING,
    STATE_NAMES,
)
from .odds_detail import (
    Odds1x2Data, Odds1x2Company, Odds1x2Snapshot,
    fetch_odds_1x2, FetchResult as OddsFetchResult,
)
from .odds_asian_overdown import (
    ChangeData, ChangeSnapshot,
    fetch_asian_change, fetch_overdown_change,
    parse_asian_handicap, parse_overdown_line,
    build_event_time, calc_minutes_to_kickoff,
    resolve_change_datetime,
    FetchResult as AsianFetchResult,
    CurrentOddsData, CompanyCurrentOdds, CurrentFetchResult,
    fetch_asian_current, fetch_overdown_current,
    CombinedFetchResult,
    fetch_asian_combined, fetch_overdown_combined,
)
from .analysis import AnalysisData, fetch_analysis, FetchResult as AnalysisFetchResult
from .storage import (
    init_db, save_matches, save_odds_1x2,
    save_odds_asian_change, save_odds_overdown_change,
    save_odds_asian_current, save_odds_overdown_current,
    save_analysis,
    get_match_ids, get_match_ids_without_odds, get_fetch_stats, get_match_meta,
    record_fetch_result, record_fetch_results, get_failed_fetch_ids,
    build_odds_change_summary,
    InvalidResponseError, DataValidationError, DatabaseSaveError,
)

from .audit import audit_database, format_audit_report, write_audit_json
