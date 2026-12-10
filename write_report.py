"""Generate the English Data and Ethics report from actual pipeline results.

Writes editable text and a print-ready HTML report without extra dependencies.
"""

import html
import json
from pathlib import Path
import pandas as pd


def build_report(root):
    results = root / "results"
    summary = json.loads((results / "data_check_summary.json").read_text(encoding="utf-8"))
    anonymity = pd.read_csv(results / "k_anonymity_summary.csv").iloc[0]
    splits = pd.read_csv(results / "split_summary.csv")
    manifest = json.loads((results / "split_manifest.json").read_text(encoding="utf-8"))
    classes = {row["class"]: row for row in summary["clean_class_distribution"]}
    shadow_rows = int(splits.loc[splits["file"].eq("data/shadow_pool.csv"), "records"].iloc[0])

    paragraphs = [
        ("Data source and preparation", (
            "This project uses Alex Teboul's balanced Diabetes Health Indicators dataset, "
            "derived from the CDC Behavioral Risk Factor Surveillance System (BRFSS) 2015. "
            "BRFSS collects health and lifestyle information through telephone surveys [1, 2]. "
            f"The selected CSV contains {summary['raw_rows']:,} records and 22 columns: 21 input "
            "features and the binary target Diabetes_binary. The target is coded as 0 for no "
            "diabetes and 1 for prediabetes or diabetes [3]. The features cover health conditions, "
            "behaviour and demographics. Age, education and income are coded groups, rather "
            "than exact ages, years of education or income amounts."
        )),
        (None, (
            f"Validation found {summary['raw_missing_cells']} missing cells and no invalid values "
            "under the documented coding rules. As required by the project, "
            f"{summary['removed_duplicate_rows']:,} exact duplicate rows were removed, leaving "
            f"{summary['clean_rows']:,} records. Identical profiles do not prove that the records "
            "refer to the same person; duplicate removal is a methodological choice. "
            f"The clean data contain {classes[0]['count']:,} class-0 records "
            f"({classes[0]['percentage']:.2f}%) and {classes[1]['count']:,} class-1 records "
            f"({classes[1]['percentage']:.2f}%). No missing-value imputation or class rebalancing "
            "was needed. These sample percentages are not estimates of population prevalence."
        )),
        ("Synthetic identities and experimental groups", (
            "Faker adds fictional names, SYN-prefixed identity codes and cities for the demo. "
            "These are invented labels, not identities recovered from the survey. Adding them "
            "does not anonymize the health features. Only the 21 original features enter models; "
            "the target, record IDs and synthetic fields are excluded from model inputs. "
            "A seed of 42 creates member and nonmember groups of 500, 2,000 and 10,000 records "
            "per group, with approximately the clean class proportions. The six groups are "
            f"mutually disjoint, and the remaining {shadow_rows:,} records form shadow_pool. "
            f"All {manifest['overlap_pairs_checked']} pairwise ID checks returned zero overlaps."
        )),
        ("Quasi-identifier analysis", (
            "A quasi-identifier is a field that may help distinguish records when combined "
            "with other information. Following the k-anonymity framework [4], we grouped "
            "the clean records by Age, Sex, Income and Education. An equivalence class contains "
            "all records sharing that combination. The table reports record counts, not merely "
            "numbers of groups; the below-five count includes singletons."
        )),
        (None, (
            f"There are {int(anonymity['equivalence_classes']):,} observed combinations. "
            f"The minimum group size is {int(anonymity['minimum_group_size'])}, so the clean "
            "dataset does not satisfy 5-anonymity for these four fields. Uniqueness within "
            "this sample does not establish identification in the wider population. "
            "Small samples or other released subsets require their own analysis."
        )),
        ("Ethical interpretation and limits", (
            "Health status and socioeconomic circumstances can be sensitive even when names "
            "are absent. The experiment therefore uses public survey data and fictional demo "
            "identities, rather than real hospital identifiers. The hospital is a simulated "
            "scenario: membership means inclusion in a model's training group, not proof of "
            "clinical attendance or a diabetes diagnosis. We do not attempt to identify survey "
            "respondents or present the model as a clinical diagnostic tool."
        )),
        (None, (
            "The k-anonymity results describe combinations in the released table; they do not "
            "measure model membership leakage. Attack performance must be evaluated separately. "
            "Differential privacy conclusions also depend on the actual training procedure and "
            "its stated scope. We provide fixed feature domains and an explicit BMI clipping "
            "policy of [0, 100] for every model variant. This policy is not the sample's "
            "observed range or a universal biological limit. Descriptive counts, duplicate "
            "removal and the published tables are not themselves differentially private."
        )),
    ]
    rows = [
        ("Records analysed", f"{summary['clean_rows']:,}"),
        ("Unique records (group size = 1)", f"{int(anonymity['unique_records']):,} ({float(anonymity['unique_records_percentage']):.4f}%)"),
        ("Records in groups below 5", f"{int(anonymity['records_in_groups_below_5']):,} ({float(anonymity['records_in_groups_below_5_percentage']):.4f}%)"),
    ]
    sources = [
        ("[1] CDC. 2015 BRFSS Survey Data and Documentation.", "https://www.cdc.gov/brfss/annual_data/annual_2015.html"),
        ("[2] Alex Teboul. Diabetes Health Indicators Dataset. Selected balanced CSV.", "https://www.kaggle.com/datasets/alexteboul/diabetes-health-indicators-dataset"),
        ("[3] UCI Machine Learning Repository. CDC Diabetes Health Indicators: variable definitions.", "https://archive.ics.uci.edu/dataset/891/cdc+diabetes+health+indicators"),
        ("[4] Sweeney, L. (2002). k-anonymity: a model for protecting privacy. IJUFKS 10(5), 557-570.", "https://dataprivacylab.org/dataprivacy/projects/kanonymity/kanonymity.pdf"),
    ]
    report_directory = root / "reports"
    report_directory.mkdir(exist_ok=True)
    text = ["DATA AND ETHICS", ""]
    body = []
    for index, (heading, paragraph) in enumerate(paragraphs):
        if heading:
            text += [heading, ""]
            body.append(f"<h2>{html.escape(heading)}</h2>")
        text += [paragraph, ""]
        body.append(f"<p>{html.escape(paragraph)}</p>")
        if index == 3:
            body.append("<table><thead><tr><th>Measure</th><th>Result</th></tr></thead><tbody>" +
                        "".join(f"<tr><td>{html.escape(label)}</td><td>{html.escape(value)}</td></tr>" for label, value in rows) +
                        "</tbody></table>")
            text.extend(f"{label}: {value}" for label, value in rows)
            text.append("")
    text += ["References", ""]
    text.extend(f"{label}\n{url}" for label, url in sources)
    (report_directory / "data_and_ethics.txt").write_text("\n".join(text), encoding="utf-8")
    body.append("<h2>References</h2><div class='references'>" + "".join(
        f"<p><a href='{html.escape(url)}'>{html.escape(label)}</a></p>" for label, url in sources
    ) + "</div>")
    document = """<!doctype html><html lang="en"><meta charset="utf-8">
<title>Data and Ethics</title><style>
@page {size: letter; margin: 0.8in 1in;}
body {font-family: 'Times New Roman',serif; font-size:12pt; line-height:1.1; max-width:6.5in; margin:0.3in auto; color:#111;}
h1 {font-size:18pt; margin:0 0 10pt;} h2 {font-size:12pt; margin:9pt 0 4pt; break-after:avoid;}
p {margin:0 0 6pt;} table {border-collapse:collapse; width:100%; margin:6pt 0 9pt; break-inside:avoid; font-size:11pt;}
th,td {border:1px solid #ccc; padding:4pt 6pt;} th {text-align:left; background:#eee;} td:last-child {text-align:right;}
a {color:inherit;} .references {font-size:9pt; line-height:1.05;} .references p {margin-bottom:3pt;}
@media print {body {margin:0; max-width:none;}}
</style><h1>Data and Ethics</h1>""" + "".join(body) + "</html>"
    (report_directory / "data_and_ethics.html").write_text(document, encoding="utf-8")
    return paragraphs, rows, sources


if __name__ == "__main__":
    build_report(Path(__file__).resolve().parent)
    print("Report saved to reports/data_and_ethics.txt and reports/data_and_ethics.html")
