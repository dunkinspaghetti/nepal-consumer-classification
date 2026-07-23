"""NCCS classification pipeline for a Nepal household socio-economic survey.

Extracted from the original run_analysis.py with no logic changes — only the
two hardcoded personal-machine paths were replaced with env-var config (see
README.md "Run it yourself"). No data is bundled with this repo; see DATA.md.
"""
import os
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix
from statsmodels.stats.weightstats import DescrStatsW
from sklearn.metrics import cohen_kappa_score

# ==========================================
# CONFIGURABLE DATA PATHS
# Point these at your own similarly-structured survey extract.
# ==========================================
INDV_DATA_PATH = os.environ.get("NCCS_INDV_DATA_PATH", "data/PCMS2021_Individual.dta")
HH_DATA_PATH = os.environ.get("NCCS_HH_DATA_PATH", "data/PCMS2021_Household.dta")

def load_and_preprocess_data(indv_path, hh_path):
    print("Loading Stata datasets...")
    indv_df = pd.read_stata(indv_path, convert_categoricals=False)
    hh_df = pd.read_stata(hh_path, convert_categoricals=False)

    indv_cols = [
        'hhid', 'prov', 'dist', 'mnid', 'mntp', 'mncl', 'dgub', 'ecob',
        'idcode0', 'q03', 'q04', 'q05', 'q07', 'q11', 'q15', 'q16', 'q17',
        'q18', 'q32', 'q33', 'q34', 'q35', 'wqnt', 'individual_wt'
    ]
    hh_cols = [
        'hhid', 'h01', 'h02', 'h03', 'h04', 'h05', 'h06', 'h07', 'h08', 'h09',
        'h10_A', 'h10_B', 'h10_C', 'h10_D', 'h10_E', 'h10_F', 'h10_G', 'h10_H',
        'h10_I', 'h10_J', 'h10_K', 'h10_L', 'h10_M', 'h10_N', 'household_wt'
    ]

    indv_selected = indv_df[[c for c in indv_cols if c in indv_df.columns]]
    hh_selected = hh_df[[c for c in hh_cols if c in hh_df.columns]]

    nccs_df = pd.merge(indv_selected, hh_selected, on='hhid', how='inner')

    education_order = [
        'No level/Level not stated', 'Nursery/K.G./Kindergarten', 'Primary education',
        'Secondary education', 'Bachelor degree or equiv.', 'Master degree or equiv.',
        'Ph.D', 'Others', 'Not reported', 'Dont know'
    ]

    def edu_category(value):
        if value == 98.0: return 'Dont know'
        if value == 99.0: return 'Not reported'
        if value == 91.0: return 'No level/Level not stated'
        if value == 0.0: return 'Nursery/K.G./Kindergarten'
        if 1.0 <= value <= 8.0: return 'Primary education'
        if 9.0 <= value <= 12.0: return 'Secondary education'
        if value == 13.0: return 'Bachelor degree or equiv.'
        if value == 14.0: return 'Master degree or equiv.'
        if value == 15.0: return 'Ph.D'
        if value == 90.0: return 'Others'
        return 'No Data'

    def occ_category(value):
        if value == 98.0: return 'Dont know'
        if value == 99.0: return 'Not reported'
        if value == 0.0: return 'Armed forces occupations'
        if value == 1.0: return 'Manager'
        if value == 2.0: return 'Professionals'
        if value == 3.0: return 'Technicians and associate prof.'
        if value == 4.0: return 'Clerical support workers'
        if value == 5.0: return 'Service and sales workers'
        if value == 6.0: return 'Skilled agri., forestry and fishery workers'
        if value == 7.0: return 'Craft and related trades workers'
        if value == 8.0: return 'Plant and machine operators and assemblers'
        if value == 9.0: return 'Elementary occupations'
        return 'No Data'

    NCCS_order = ['E', 'D', 'C', 'B', 'A']
    def NCCS_category(value):
        if value == 1: return 'E'
        if value == 2: return 'D'
        if value == 3: return 'C'
        if value == 4: return 'B'
        if value == 5: return 'A'
        return 'No Data'

    nccs_df['education'] = nccs_df['q17'].apply(edu_category).astype(pd.CategoricalDtype(categories=education_order, ordered=True))
    nccs_df['NCCS'] = nccs_df['wqnt'].apply(NCCS_category).astype(pd.CategoricalDtype(categories=NCCS_order, ordered=True))

    ignore_categories = ['Others', 'Not reported', 'Dont know']
    education_rank = {level: i for i, level in enumerate(education_order) if level not in ignore_categories}
    nccs_df['edu_rank'] = nccs_df['education'].map(education_rank)
    max_rank_per_hh = nccs_df.groupby('hhid')['edu_rank'].max()
    rank_to_edu = {v: k for k, v in education_rank.items()}
    nccs_df['education_top'] = nccs_df['hhid'].map(max_rank_per_hh).map(rank_to_edu)
    nccs_df.drop('edu_rank', axis=1, inplace=True)
    nccs_df['education_top'] = nccs_df['education_top'].fillna('No valid education data')

    hh_heads_df = nccs_df[nccs_df['q03'] == 1].copy().reset_index(drop=True)
    hh_heads_df['occupation_hhhead'] = hh_heads_df['q32'].apply(occ_category)

    hh_heads_df = hh_heads_df[
        (~hh_heads_df['education_top'].isin(['No valid education data'])) &
        (~hh_heads_df['occupation_hhhead'].isin(['No Data', 'Dont know', 'Not reported']))
    ].copy()

    education_order2 = [e for e in education_order if e not in ignore_categories]
    hh_heads_df['education_top'] = pd.Categorical(hh_heads_df['education_top'], categories=education_order2, ordered=True)

    occupation_order = [
        'Elementary occupations', 'Skilled agri., forestry and fishery workers',
        'Craft and related trades workers', 'Plant and machine operators and assemblers',
        'Service and sales workers', 'Clerical support workers', 'Armed forces occupations',
        'Technicians and associate prof.', 'Manager', 'Professionals'
    ]
    hh_heads_df['occupation_hhhead'] = pd.Categorical(hh_heads_df['occupation_hhhead'], categories=occupation_order, ordered=True)

    durables_cols = ['h10_A', 'h10_B', 'h10_C', 'h10_D', 'h10_E', 'h10_F', 'h10_G', 'h10_H', 'h10_I', 'h10_J', 'h10_K', 'h10_L', 'h10_M', 'h10_N']
    hh_heads_df['amenity_score'] = (hh_heads_df[durables_cols] == 1).sum(axis=1)

    print(f"Processed {len(hh_heads_df)} household head records.")
    return hh_heads_df

def calculate_adjacent_class_errors(y_true, y_pred, weights):
    class_map = {'E': 0, 'D': 1, 'C': 2, 'B': 3, 'A': 4}
    y_true_int = np.array([class_map[val] for val in y_true])
    y_pred_int = np.array([class_map[val] for val in y_pred])

    diff = np.abs(y_true_int - y_pred_int)
    incorrect = diff > 0

    if np.sum(incorrect) == 0:
        return 0.0, 0.0

    total_incorrect_weight = np.sum(weights[incorrect])
    adjacent_incorrect_weight = np.sum(weights[incorrect & (diff == 1)])

    pct_incorrect_adjacent = (adjacent_incorrect_weight / total_incorrect_weight) * 100
    pct_total_adjacent = (adjacent_incorrect_weight / np.sum(weights)) * 100

    print(f"  % of incorrect predictions off by exactly 1 class: {pct_incorrect_adjacent:.2f}%")
    print(f"  % of total population off by exactly 1 class: {pct_total_adjacent:.2f}%")
    return pct_incorrect_adjacent, pct_total_adjacent

def train_and_evaluate_weighted(df, feature_cols, target_col='NCCS', weight_col='household_wt'):
    df_model = df[feature_cols + [target_col, weight_col]].dropna()
    X = df_model[feature_cols]
    y = df_model[target_col]
    weights = df_model[weight_col]

    X_train, X_test, y_train, y_test, w_train, w_test = train_test_split(
        X, y, weights, test_size=0.2, random_state=42, stratify=y
    )

    numeric_cols = X.select_dtypes(include=['int64', 'float64']).columns.tolist()
    categorical_cols = X.select_dtypes(exclude=['int64', 'float64']).columns.tolist()

    preprocessor = ColumnTransformer(
        transformers=[
            ('cat', OneHotEncoder(handle_unknown='ignore'), categorical_cols),
            ('num', StandardScaler(), numeric_cols)
        ],
        remainder='drop'
    )

    pipeline = Pipeline(steps=[
        ('preprocessor', preprocessor),
        ('classifier', RandomForestClassifier(n_estimators=100, max_depth=8, random_state=42, class_weight='balanced'))
    ])

    pipeline.fit(X_train, y_train, classifier__sample_weight=w_train)
    y_pred = pipeline.predict(X_test)

    weighted_counts = y_test.groupby(y_test).apply(lambda x: weights.loc[x.index].sum())
    baseline_weighted_pct = (weighted_counts.max() / weighted_counts.sum()) * 100
    print(f"Weighted Majority-Class Baseline: {baseline_weighted_pct:.2f}%")

    accuracy = accuracy_score(y_test, y_pred, sample_weight=w_test)
    macro_p, macro_r, macro_f, _ = precision_recall_fscore_support(
        y_test, y_pred, sample_weight=w_test, average='macro'
    )
    print(f"Weighted Accuracy: {accuracy*100:.2f}%")
    print(f"Weighted Macro F1-Score: {macro_f:.4f}")

    classes = ['E', 'D', 'C', 'B', 'A']
    p, r, f, s = precision_recall_fscore_support(
        y_test, y_pred, sample_weight=w_test, labels=classes
    )

    report_df = pd.DataFrame({
        'Class': classes,
        'Precision (W)': p,
        'Recall (W)': r,
        'F1-Score (W)': f,
        'Support (W)': s
    })
    print("\nPer-Class Weighted Performance:")
    print(report_df.to_markdown(index=False, tablefmt='grid'))
    print()

    calculate_adjacent_class_errors(y_test, y_pred, w_test)
    return pipeline, report_df, accuracy, baseline_weighted_pct

def build_nccs_grades_and_evaluate(df, target_col='NCCS', weight_col='household_wt'):
    df_act2 = df[[target_col, weight_col, 'education_top', 'amenity_score',
                 'occupation_hhhead', 'prov', 'dgub', 'ecob']].dropna().copy()
    df_act2.rename(columns={'amenity_score': 'nccs_durable_count'}, inplace=True)
    df_act2['education_rank'] = df_act2['education_top'].cat.codes

    df_act2['education_norm'] = df_act2['education_rank'] / 6.0
    df_act2['durable_norm'] = df_act2['nccs_durable_count'] / 14.0
    df_act2['composite'] = 0.5 * df_act2['education_norm'] + 0.5 * df_act2['durable_norm']

    w_stats = DescrStatsW(df_act2['composite'], weights=df_act2[weight_col])
    quantiles = w_stats.quantile([0.2, 0.4, 0.6, 0.8]).values

    grades = ['E', 'D', 'C', 'B', 'A']
    df_act2['nccs_grade'] = pd.cut(
        df_act2['composite'],
        bins=[-np.inf] + list(quantiles) + [np.inf],
        labels=grades,
        include_lowest=True
    )

    crosstab = pd.crosstab(
        df_act2['nccs_grade'],
        df_act2[target_col],
        values=df_act2[weight_col],
        aggfunc='sum',
        normalize=False
    ).reindex(index=grades[::-1], columns=grades)

    y_true = df_act2[target_col].astype(str)
    y_pred = df_act2['nccs_grade'].astype(str)
    weights = df_act2[weight_col].values
    total_wt = np.sum(weights)

    exact_mask = (y_true == y_pred)
    exact_agreement = np.sum(weights[exact_mask]) / total_wt

    rank_map = {'E': 0, 'D': 1, 'C': 2, 'B': 3, 'A': 4}
    y_true_rank = np.array([rank_map[x] for x in y_true])
    y_pred_rank = np.array([rank_map[x] for x in y_pred])
    adjacent_mask = np.abs(y_true_rank - y_pred_rank) <= 1
    adjacent_agreement = np.sum(weights[adjacent_mask]) / total_wt

    kappa = cohen_kappa_score(y_true, y_pred, weights='linear', sample_weight=weights)

    print(f"Weighted Exact Agreement Rate: {exact_agreement * 100:.2f}%")
    print(f"Weighted Adjacent Agreement Rate (within 1 class): {adjacent_agreement * 100:.2f}%")
    print(f"Weighted Linear Cohen's Kappa: {kappa:.4f}\n")

    print("Survey-Weighted Crosstab (Columns: target wqnt, Rows: constructed nccs_grade):")
    print(crosstab.to_markdown(tablefmt='grid'))
    print("\n")

    df_act2['true_rank'] = y_true_rank
    df_act2['pred_rank'] = y_pred_rank
    df_act2['rank_diff'] = df_act2['pred_rank'] - df_act2['true_rank']

    return df_act2

def characterize_divergence(df_act2, weight_col='household_wt'):
    poor_prof = df_act2[df_act2['rank_diff'] >= 2]
    rich_less_edu = df_act2[df_act2['rank_diff'] <= -2]
    total_wt = df_act2[weight_col].sum()

    print(f"Asset-Poor Professionals (NCCS >= wqnt + 2): {poor_prof[weight_col].sum() / total_wt * 100:.2f}% of population")
    print(f"Asset-Rich, Less-Educated (wqnt >= NCCS + 2): {rich_less_edu[weight_col].sum() / total_wt * 100:.2f}% of population\n")

    def print_group_profile(group_df, name):
        if len(group_df) == 0:
            print(f"No records in group: {name}")
            return
        print(f"=== PROFILE FOR: {name} ===")

        occ_w = group_df.groupby('occupation_hhhead')[weight_col].sum()
        occ_pct = (occ_w / occ_w.sum()) * 100
        print("\nTop Occupations (% of group weight):")
        print(occ_pct.sort_values(ascending=False).head(5).reset_index().rename(columns={'occupation_hhhead': 'Occupation', weight_col: '% Weight'}).to_markdown(index=False, tablefmt='grid'))

        prov_w = group_df.groupby('prov')[weight_col].sum()
        prov_pct = (prov_w / prov_w.sum()) * 100
        print("\nTop Provinces (% of group weight):")
        print(prov_pct.sort_values(ascending=False).head(3).reset_index().rename(columns={'prov': 'Province', weight_col: '% Weight'}).to_markdown(index=False, tablefmt='grid'))

        dgub_w = group_df.groupby('dgub')[weight_col].sum()
        dgub_pct = (dgub_w / dgub_w.sum()) * 100
        print("\nUrban/Rural Index (dgub) (% of group weight):")
        print(dgub_pct.sort_values(ascending=False).reset_index().rename(columns={'dgub': 'dgub (1=Urban, 2=Rural)', weight_col: '% Weight'}).to_markdown(index=False, tablefmt='grid'))
        print("-" * 60)

    print_group_profile(poor_prof, "Asset-Poor Professionals (NCCS >= wqnt + 2)")
    print_group_profile(rich_less_edu, "Asset-Rich, Less-Educated (wqnt >= NCCS + 2)")

if __name__ == "__main__":
    if os.path.exists(INDV_DATA_PATH) and os.path.exists(HH_DATA_PATH):
        df_clean = load_and_preprocess_data(INDV_DATA_PATH, HH_DATA_PATH)

        print("\n================= ACT 1: TARGET LEAKAGE MODELS =================")
        honest_features_minimal = ['education_top', 'occupation_hhhead']
        honest_features_full = [
            'education_top', 'occupation_hhhead', 'prov', 'dgub', 'ecob',
            'h02', 'h03', 'h04', 'h05', 'h06', 'h07', 'h08', 'h09'
        ]
        leaky_features = [
            'education_top', 'occupation_hhhead', 'prov', 'dgub', 'ecob',
            'h02', 'h03', 'h04', 'h05', 'h06', 'h07', 'h08', 'h09',
            'h10_A', 'h10_B', 'h10_C', 'h10_D', 'h10_E', 'h10_F', 'h10_G',
            'h10_H', 'h10_I', 'h10_J', 'h10_K', 'h10_L', 'h10_M', 'h10_N',
            'amenity_score'
        ]

        print("\n================ MODEL A: MINIMAL CORE (HONEST) ================")
        train_and_evaluate_weighted(df_clean, honest_features_minimal)

        print("\n================ MODEL B: FULL STRUCTURAL (HONEST) ================")
        train_and_evaluate_weighted(df_clean, honest_features_full)

        print("\n================ MODEL C: LEAKY MODEL ==========================")
        train_and_evaluate_weighted(df_clean, leaky_features)

        print("\n================= ACT 2: NCCS GRID ADAPTATION =================")
        df_act2 = build_nccs_grades_and_evaluate(df_clean)
        characterize_divergence(df_act2)

    else:
        print("Data files not found at configured paths:")
        print(f"Individual: {INDV_DATA_PATH}")
        print(f"Household: {HH_DATA_PATH}")
        print("\nSet NCCS_INDV_DATA_PATH and NCCS_HH_DATA_PATH env vars, or place")
        print("your own similarly-structured survey extract at the default paths above.")
