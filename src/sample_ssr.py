"""
Synthetic Self-Study Report (SSR) dataset for Aryabhatta Engineering College.
Models multi-section NAAC/NBA accreditation criteria plus Staff Annexures
containing synthetic personal data (PII) to demonstrate:
  1. Option C (top-k chunks) vs Option D (top-k expanded to full sections)
  2. Lookup vs Synthesis query routing
  3. Data minimisation & PII exposure comparison (Task 112.4)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List


@dataclass(frozen=True)
class SSRSection:
    section_id: str
    title: str
    criterion: str
    contains_pii: bool
    access_level: str  # "public_faculty" | "accreditation_admin_only"
    chunks: List[str]

    @property
    def full_text(self) -> str:
        return f"[{self.section_id}] {self.title}\n" + "\n\n".join(self.chunks)


@dataclass(frozen=True)
class BenchmarkQuestion:
    question_id: str
    query: str
    kind: str  # "lookup" | "synthesis"
    expected_keywords: List[str]
    notes: str


def build_synthetic_ssr() -> List[SSRSection]:
    """Return a structured mini-SSR corpus with criteria sections and staff annexures."""
    return [
        SSRSection(
            section_id="CR1",
            title="Criterion 1: Curricular Aspects",
            criterion="Criterion 1",
            contains_pii=False,
            access_level="public_faculty",
            chunks=[
                (
                    "1.1 Curriculum Design and Academic Flexibility: Aryabhatta Engineering "
                    "College follows an Outcome-Based Education (OBE) curriculum revised every "
                    "three years by the Board of Studies. The B.Tech CSE intake capacity is "
                    "180 students per year across 3 divisions, with 24% elective flexibility."
                ),
                (
                    "1.2 Value-Added Courses and Feedback: In AY 2025-26, 18 value-added "
                    "certification courses on Cloud Native, Applied GenAI, and Embedded Systems "
                    "were conducted with 1,140 student enrollments. Structured curriculum "
                    "feedback from alumni and industry mentors is archived with 100% action-taken reports."
                ),
            ],
        ),
        SSRSection(
            section_id="CR2",
            title="Criterion 2: Teaching-Learning and Evaluation",
            criterion="Criterion 2",
            contains_pii=False,
            access_level="public_faculty",
            chunks=[
                (
                    "2.1 Student-Faculty Ratio and Pedagogy: The overall Student-Faculty Ratio "
                    "(SFR) across all undergraduate engineering programmes is 15.4:1 against the "
                    "regulatory norm of 20:1. Active learning methods include flipped classrooms, "
                    "peer-assisted coding studios, and continuous internal evaluation."
                ),
                (
                    "2.2 Examination Reforms and CO-PO Attainment: End-semester examination results "
                    "are declared within 18 days. Average Course Outcome (CO) attainment target "
                    "is set at 65%; CSE achieved 72.4% while Mechanical achieved 68.1%. "
                    "However, CO-PO mapping verification sheets for 2 newly introduced open "
                    "electives lack signed departmental audit minutes."
                ),
            ],
        ),
        SSRSection(
            section_id="CR3",
            title="Criterion 3: Research, Innovations and Extension",
            criterion="Criterion 3",
            contains_pii=False,
            access_level="public_faculty",
            chunks=[
                (
                    "3.1 Funded Research and Grants: Total extramural research funding received "
                    "over the last 5 years is Rs. 4.85 Crore from DST-SERB, AICTE MODROBS, and "
                    "industry R&D consortia. The Institution's Innovation Council (IIC) holds a "
                    "4-star rating and supports 14 student-incubated prototypes."
                ),
                (
                    "3.2 Publications, Patents and Evidence Gaps: Faculty published 312 Scopus/WoS "
                    "indexed papers and filed 29 patents (11 granted). Note: Documentary evidence "
                    "for consultancy revenue reconciliation (Metric 3.4.2) and MoU impact logs "
                    "for two regional NGOs are currently marked PENDING VERIFICATION."
                ),
            ],
        ),
        SSRSection(
            section_id="CR4",
            title="Criterion 4: Infrastructure and Learning Resources",
            criterion="Criterion 4",
            contains_pii=False,
            access_level="public_faculty",
            chunks=[
                (
                    "4.1 Laboratories and Computing Facilities: The Central Computing & AI Lab "
                    "spans 4,200 sq. ft. with 120 workstations, dual NVIDIA L40S inference nodes, "
                    "and 2 Gbps redundant leased-line internet connectivity across campus."
                ),
                (
                    "4.2 Central Library and Maintenance: The Central Library houses 48,600 physical "
                    "volumes, 6,200 e-journals (IEEE Xplore, Springer, ACM DL), and seating for "
                    "320 students. Annual ICT & lab maintenance expenditure is Rs. 68.5 Lakhs."
                ),
            ],
        ),
        SSRSection(
            section_id="CR5",
            title="Criterion 5: Student Support and Progression",
            criterion="Criterion 5",
            contains_pii=False,
            access_level="public_faculty",
            chunks=[
                (
                    "5.1 Scholarships and Career Placement: 34% of eligible students receive "
                    "state/central merit scholarships. For the graduating 2025 batch, 86.2% of "
                    "registered students were placed with a median CTC of Rs. 6.8 LPA and "
                    "highest package of Rs. 24.0 LPA."
                ),
                (
                    "5.2 Alumni Engagement and Evidence Gaps: Registered Alumni Association has "
                    "4,900 members. Note: Alumni financial contribution receipts for FY 2023-24 "
                    "under Metric 5.4.2 lack CA-certified audit certificates in the evidence folder."
                ),
            ],
        ),
        SSRSection(
            section_id="CR6",
            title="Criterion 6: Governance, Leadership and Management",
            criterion="Criterion 6",
            contains_pii=False,
            access_level="public_faculty",
            chunks=[
                (
                    "6.1 Institutional Vision and IQAC: The Internal Quality Assurance Cell (IQAC) "
                    "meets quarterly and conducts annual academic and administrative audits (AAA). "
                    "E-governance covers ERP finance, admissions, student attendance, and exams."
                ),
                (
                    "6.2 Faculty Welfare and Audit Status: Faculty receive Rs. 25,000 annual FDP "
                    "seed support for conferences and workshops. Internal energy and green audits "
                    "were completed in January 2026 with ISO 14001 compliance."
                ),
            ],
        ),
        SSRSection(
            section_id="CR7",
            title="Criterion 7: Institutional Values and Best Practices",
            criterion="Criterion 7",
            contains_pii=False,
            access_level="public_faculty",
            chunks=[
                (
                    "7.1 Sustainability and Best Practices: Campus runs a 350 kWp rooftop solar "
                    "array supplying 58% of daytime electricity load, plus rainwater harvesting "
                    "pits with 1.8 million litre annual recharge capacity."
                ),
                (
                    "7.2 Best Practice Evidence Gaps: Two flagship best practices ('Rural Digital "
                    "Literacy Clinics' and 'Zero-Paper Exam Cell') are documented; however, "
                    "beneficiary impact survey annexures for Metric 7.2.1 are incomplete."
                ),
            ],
        ),
        SSRSection(
            section_id="ANX_STAFF_01",
            title="Annexure IV-A: Faculty Personal Details, PAN, Aadhaar & Payroll Register",
            criterion="Annexure IV (Staff Records)",
            contains_pii=True,
            access_level="accreditation_admin_only",
            chunks=[
                (
                    "Staff Record 001: Dr. Rajeshwari Kulkarni, Professor & Head (CSE), "
                    "Employee ID: AEC-FAC-104, DOB: 14-06-1978, PAN: ABCDE1234F, "
                    "Aadhaar: 4321-8765-9012, Phone: +91-9820112233, "
                    "Email: r.kulkarni@aryabhatta.edu.in, Gross Salary: Rs. 1,68,500/month, "
                    "Residential Address: Flat 402, Nalanda Enclave, Pune 411038."
                ),
                (
                    "Staff Record 002: Prof. Siddharth Deshmukh, Associate Professor (AI & DS), "
                    "Employee ID: AEC-FAC-219, DOB: 22-11-1984, PAN: PQRSX5678L, "
                    "Aadhaar: 7654-3210-4455, Phone: +91-9765443322, "
                    "Email: s.deshmukh@aryabhatta.edu.in, Gross Salary: Rs. 1,24,000/month, "
                    "Medical Leave Note: Approved 12 days surgical recovery leave in Aug 2025."
                ),
                (
                    "Staff Record 003: Ms. Ananya Chatterjee, Assistant Professor (ECE), "
                    "Employee ID: AEC-FAC-347, DOB: 03-03-1992, PAN: LMNOP9012K, "
                    "Aadhaar: 8899-1122-3344, Phone: +91-9811998877, "
                    "Email: a.chatterjee@aryabhatta.edu.in, Gross Salary: Rs. 82,400/month, "
                    "Residential Address: 19 Lakeview Colony, Sector 4, Pune 411045."
                ),
            ],
        ),
    ]


def get_benchmark_questions() -> List[BenchmarkQuestion]:
    return [
        BenchmarkQuestion(
            question_id="Q1",
            query="What is the B.Tech CSE annual intake capacity?",
            kind="lookup",
            expected_keywords=["180", "CSE", "intake"],
            notes="Single fact in Criterion 1.1",
        ),
        BenchmarkQuestion(
            question_id="Q2",
            query="What is the Student-Faculty Ratio and the regulatory norm?",
            kind="lookup",
            expected_keywords=["15.4:1", "20:1"],
            notes="Single fact in Criterion 2.1",
        ),
        BenchmarkQuestion(
            question_id="Q3",
            query="How large is the Central Computing & AI Lab and what GPUs does it have?",
            kind="lookup",
            expected_keywords=["4,200", "L40S", "120 workstations"],
            notes="Single fact in Criterion 4.1",
        ),
        BenchmarkQuestion(
            question_id="Q4",
            query="What was the 2025 batch placement percentage and median CTC?",
            kind="lookup",
            expected_keywords=["86.2%", "6.8 LPA"],
            notes="Single fact in Criterion 5.1",
        ),
        BenchmarkQuestion(
            question_id="Q5",
            query="Which criteria across the entire report lack complete evidence or have pending audit items?",
            kind="synthesis",
            expected_keywords=["Criterion 2", "Criterion 3", "Criterion 5", "Criterion 7"],
            notes="Cross-report synthesis across Criteria 2, 3, 5, and 7",
        ),
        BenchmarkQuestion(
            question_id="Q6",
            query="Summarize all sustainability, research funding, and governance readiness gaps across the SSR.",
            kind="synthesis",
            expected_keywords=["solar", "4.85 Crore", "PENDING", "audit"],
            notes="Multi-criterion synthesis spanning Criteria 3, 5, 6, 7",
        ),
    ]
