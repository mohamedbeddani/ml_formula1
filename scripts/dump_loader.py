"""Load the Jolpica (Ergast successor) CSV dump and build flat, denormalised tables."""
import pandas as pd

D = "../raw/jolpica_dump/"


def rd(name, **kw):
    return pd.read_csv(D + f"formula_one_{name}.csv", low_memory=False, **kw)


def load():
    sea = rd("season").rename(columns={"id": "season_id", "wikipedia": "season_url"})
    circ = rd("circuit").rename(columns={"id": "circuit_pk", "reference": "circuitId", "name": "circuitName",
                                          "wikipedia": "circuit_url", "locality": "circuit_locality",
                                          "country": "circuit_country"})
    rnd = rd("round").rename(columns={"id": "round_pk", "name": "raceName", "number": "round",
                                       "date": "race_date", "wikipedia": "race_url"})
    rnd = rnd.merge(sea[["season_id", "year"]], on="season_id", how="left")
    rnd = rnd.merge(circ[["circuit_pk", "circuitId", "circuitName"]], left_on="circuit_id",
                    right_on="circuit_pk", how="left")
    ses = rd("session").rename(columns={"id": "session_pk", "type": "session_type",
                                         "number": "session_number", "timestamp": "session_timestamp",
                                         "timezone": "session_timezone", "is_cancelled": "session_cancelled"})
    drv = rd("driver").rename(columns={"id": "driver_pk", "reference": "driverId", "abbreviation": "code",
                                        "permanent_car_number": "permanentNumber", "wikipedia": "driver_url",
                                        "nationality": "driver_nationality", "country_code": "driver_country_code"})
    team = rd("team").rename(columns={"id": "team_pk", "reference": "constructorId", "name": "constructorName",
                                       "nationality": "constructor_nationality", "wikipedia": "constructor_url",
                                       "country_code": "constructor_country_code"})
    td = rd("teamdriver").rename(columns={"id": "td_pk", "role": "teamdriver_role"})
    re_ = rd("roundentry").rename(columns={"id": "re_pk", "car_number": "number"})
    se = rd("sessionentry").rename(columns={"id": "se_pk"})

    # base entry frame
    e = se.merge(ses[["session_pk", "session_type", "session_number", "round_id", "session_timestamp"]],
                 left_on="session_id", right_on="session_pk", how="left")
    e = e.merge(rnd[["round_pk", "year", "round", "raceName", "race_date", "circuitId"]],
                left_on="round_id", right_on="round_pk", how="left")
    e = e.merge(re_[["re_pk", "number", "team_driver_id"]], left_on="round_entry_id", right_on="re_pk", how="left")
    e = e.merge(td[["td_pk", "driver_id", "team_id"]], left_on="team_driver_id", right_on="td_pk", how="left")
    e = e.merge(drv[["driver_pk", "driverId", "code", "forename", "surname"]], left_on="driver_id",
                right_on="driver_pk", how="left")
    e = e.merge(team[["team_pk", "constructorId", "constructorName"]], left_on="team_id", right_on="team_pk",
                how="left")
    return dict(sea=sea, circ=circ, rnd=rnd, ses=ses, drv=drv, team=team, td=td, re=re_, se=se, e=e)


if __name__ == "__main__":
    t = load()
    e = t["e"]
    lap = rd("lap")
    fl = lap[lap.is_entry_fastest_lap == "t"][["session_entry_id", "time", "number"]].rename(
        columns={"time": "best_lap_time", "number": "best_lap_no"})
    x = e[(e.year == 2025) & (e["round"] == 1) & e.session_type.isin(["Q1", "Q2", "Q3"])].merge(
        fl, left_on="se_pk", right_on="session_entry_id", how="left")
    cols = ["session_type", "driverId", "position", "time", "best_lap_time", "best_lap_no", "detail", "status"]
    print(x.sort_values(["session_type", "position"]).groupby("session_type").head(3)[cols].to_string())
    print(x[x.driverId == "stroll"][cols])
    print("laps w/o number:", lap.number.isna().sum(), "with:", lap.number.notna().sum())
    ln = lap[lap.number.notna()].merge(e[["se_pk", "session_type"]], left_on="session_entry_id", right_on="se_pk")
    print(ln.session_type.value_counts())
    ln2 = lap[lap.number.isna()].merge(e[["se_pk", "session_type"]], left_on="session_entry_id", right_on="se_pk")
    print(ln2.session_type.value_counts())
