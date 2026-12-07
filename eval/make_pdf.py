"""Generate the synthetic 2-page PDF test document (eval/docs/04_contract.pdf)."""
from pathlib import Path

from reportlab.lib.pagesizes import letter
from reportlab.pdfgen import canvas

PAGES = [
    [
        "SERVICES AGREEMENT",
        "",
        "This agreement is made between Meridian Analytics LLC, located at",
        "1450 Commerce Boulevard, Austin, TX 78701, and Oakfield Health Partners.",
        "",
        "1. Scope. Meridian will deliver the data platform known internally as",
        "Project Lantern. Lantern covers reporting dashboards and a monthly audit.",
        "",
        "2. Fees. Oakfield will pay $120,000 per year, billed quarterly, to",
        "ACCT 99120344871.",
    ],
    [
        "3. Term. The agreement runs for 12 months and renews automatically.",
        "",
        "4. Contacts. Meridian account lead: Hannah Kowalski,",
        "hkowalski@meridiananalytics.io, (512) 555-0123.",
        "Oakfield sponsor: Raj Patel, Chief Operating Officer.",
        "",
        "Signed: Hannah Kowalski for Meridian; Raj Patel for Oakfield.",
    ],
]


def main(out: Path):
    c = canvas.Canvas(str(out), pagesize=letter)
    for lines in PAGES:
        y = 720
        for line in lines:
            c.drawString(72, y, line)
            y -= 18
        c.showPage()
    c.save()


if __name__ == "__main__":
    main(Path(__file__).parent / "docs" / "04_contract.pdf")
