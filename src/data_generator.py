import os
import sys
from pathlib import Path

# Ensure project root is in sys.path
_ROOT = str(Path(__file__).resolve().parent.parent)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from src.config import POLICIES_DIR

SCHEME_DOCS = [
    {
        "filename": "pm_kisan.pdf",
        "txt_filename": "pm_kisan.txt",
        "title": "Pradhan Mantri Kisan Samman Nidhi (PM-KISAN)",
        "ministry": "Ministry of Agriculture and Farmers Welfare, Government of India",
        "category": "Agriculture & Rural Development",
        "content": """
GOVERNMENT OF INDIA - MINISTRY OF AGRICULTURE & FARMERS WELFARE
OPERATIONAL GUIDELINES: PRADHAN MANTRI KISAN SAMMAN NIDHI (PM-KISAN)

1. SCHEME OVERVIEW & OBJECTIVE
The Pradhan Mantri Kisan Samman Nidhi (PM-KISAN) is a Central Sector Scheme with 100% funding from the Government of India. The primary objective is to supplement the financial needs of all landholding farmers' families in procuring various inputs related to agriculture and allied activities, as well as domestic needs. It aims to protect farmers from the clutches of informal moneylenders and ensure continuity in farm operations.

2. FINANCIAL BENEFIT & DISBURSEMENT
- Benefit Amount: Direct financial benefit of INR 6,000 per annum per eligible farmer family.
- Disbursement Mode: Payable in three equal four-monthly installments of INR 2,000 each.
- Transfer Mechanism: Direct Benefit Transfer (DBT) directly into the Aadhaar-seeded bank accounts of beneficiaries via the Public Financial Management System (PFMS).
- Installment Periods: Period 1 (April to July), Period 2 (August to November), Period 3 (December to March).

3. ELIGIBILITY CRITERIA
- All landholding farmer families having cultivable landholding in their names as per the state land records are eligible.
- A 'Farmer Family' is defined as a family consisting of husband, wife, and minor children.
- Mandatory Requirement: Aadhaar number linkage with the bank account and completion of e-KYC on the PM-KISAN portal or through OTP / Biometric verification at Common Service Centres (CSCs).
- Mandatory Requirement: Land record authentication (Bhulekh / Khatauni linkage) with state land databases.

4. EXCLUSION CRITERIA (WHO IS NOT ELIGIBLE)
The following categories of beneficiaries of higher economic status are strictly excluded:
a) All Institutional Landholders.
b) Farmer families in which one or more of its members belong to the following categories:
   - Former and present holders of constitutional posts.
   - Former and present Ministers/State Ministers, MPs, MLAs, MLCs, Mayors of Municipal Corporations, Chairpersons of District Panchayats.
   - All serving or retired officers and employees of Central/State Government Ministries/Offices/Departments and their field units, Central or State PSEs, Attached offices/Autonomous Institutions under Govt, as well as regular employees of Local Bodies (Excluding Multi-Tasking Staff / Class IV / Group D employees).
   - All superannuated/retired pensioners whose monthly pension is INR 10,000 or more (excluding Group D / Class IV employees).
   - All persons who paid Income Tax in the last assessment year.
   - Professionals like Doctors, Engineers, Lawyers, Chartered Accountants, and Architects registered with professional bodies and carrying out practice.

5. REGISTRATION AND APPLICATION PROCEDURE
- Online Registration: Farmers can register through the official portal (https://pmkisan.gov.in) under the 'Farmers Corner' by selecting 'New Farmer Registration'.
- Mobile App: Registration available via the PMKISAN Mobile App using facial recognition e-KYC.
- Offline Registration: Farmers can visit nearest Common Service Centres (CSCs) or State Nodal Officers (Agriculture Department).
- Mandatory Documents:
  1. Aadhaar Card
  2. Land Ownership Documents (RoR / Khasra / Khatauni copy)
  3. Active Bank Account details (IFSC Code and Account Number linked with Aadhaar)
  4. Mobile Number linked with Aadhaar for OTP verification.

6. GRIEVANCE REDRESSAL AND HELPLINES
- PM-KISAN Toll-Free Helpline: 155261 / 1800115526
- Direct Contact Number: 011-23381092, 011-23382401
- Email Support: pmkisan-ict@gov.in
- Online Query: Lodge issues via the 'Helpdesk' tab on pmkisan.gov.in.
"""
    },
    {
        "filename": "ayushman_bharat.pdf",
        "txt_filename": "ayushman_bharat.txt",
        "title": "Ayushman Bharat Pradhan Mantri Jan Arogya Yojana (AB PM-JAY)",
        "ministry": "Ministry of Health and Family Welfare / National Health Authority (NHA)",
        "category": "Healthcare & Sanitation",
        "content": """
GOVERNMENT OF INDIA - NATIONAL HEALTH AUTHORITY
OPERATIONAL GUIDELINES: AYUSHMAN BHARAT PRADHAN MANTRI JAN AROGYA YOJANA (AB PM-JAY)

1. SCHEME OVERVIEW & OBJECTIVE
Ayushman Bharat PM-JAY is the world's largest government-funded health assurance scheme. It aims to provide secondary and tertiary care hospitalization coverage to vulnerable and low-income families, shielding them from catastrophic health expenditures that push millions into poverty.

2. HEALTH COVERAGE AND BENEFIT ENTITLEMENT
- Cover Amount: Cashless and paperless health insurance cover of up to INR 5,00,000 (5 Lakhs) per family per year.
- Family Cap: No restriction on family size, age, or gender. All eligible family members are covered.
- Pre-existing Conditions: All pre-existing diseases are covered from Day 1 of enrollment.
- Scope of Coverage:
  * Over 1,949 medical and surgical procedures across 27 specialties (oncology, cardiology, neurosurgery, orthopedics, etc.).
  * Medical examination, treatment, and consultation.
  * Pre-hospitalization expenses (up to 3 days) and post-hospitalization expenses (up to 15 days including diagnostics and medicines).
  * Intensive and non-intensive care services, medical implantation, and room charges.

3. ELIGIBILITY & TARGET POPULATION
- Beneficiary identification is based on Socio-Economic Caste Census (SECC 2011) deprivation criteria in rural and occupational criteria in urban areas.
- Rural Criteria (D1 to D7 categories):
  * Families living in one room with kuccha walls and kuccha roof (D1).
  * Families with no adult member aged 16 to 59 (D2).
  * Female-headed households with no adult male member aged 16 to 59 (D3).
  * Families having disabled members and no able-bodied adult member (D4).
  * SC/ST households (D5).
  * Landless households deriving a major part of their income from manual casual labour (D7).
- Urban Criteria: 11 defined occupational categories (e.g., ragpickers, domestic workers, street vendors, construction workers, transport workers, sanitation workers, mechanics, tailors).
- Universal Expansion: Senior citizens aged 70 years and above across India are now eligible for up to INR 5 Lakh dedicated top-up coverage regardless of family income (Ayushman Vay Vandana).

4. HOW TO ACCESS CARE & GET THE AYUSHMAN CARD
- Checking Eligibility: Visit https://beneficiary.nha.gov.in or download the Ayushman App and log in using Aadhaar or Ration Card number.
- Card Generation:
  1. Complete e-KYC using Aadhaar OTP, Iris scan, or Facial Recognition.
  2. Download the digital Ayushman Card (PVC Golden Card).
- Hospital Admission:
  * Visit any empaneled public or private hospital (EHCP) nationwide.
  * Approach the 'Ayushman Mitra' desk at the hospital.
  * Present the Ayushman Card or Aadhaar number for seamless cashless admission.

5. EXCLUSIONS AND FRAUD CONTROL
- Households owning motorized 2/3/4 wheelers, mechanized fishing boats, or motorized agricultural equipment.
- Households with government employees or paying income/professional taxes.
- Unauthorized charging by empaneled hospitals is strictly penalised with immediate de-empanelment.

6. HELPLINE & GRIEVANCE ESCALATION
- National Toll-Free Helpline: 14555 or 1800-111-565 (Available 24x7 in multiple Indian languages)
- Grievance Portal: https://grievance.pmjay.gov.in
- NHA Helpdesk: Central Grievance Redressal Management System (CGRMS).
"""
    },
    {
        "filename": "pm_awas_yojana.pdf",
        "txt_filename": "pm_awas_yojana.txt",
        "title": "Pradhan Mantri Awas Yojana - Gramin (PMAY-G)",
        "ministry": "Ministry of Rural Development, Government of India",
        "category": "Housing & Infrastructure",
        "content": """
GOVERNMENT OF INDIA - MINISTRY OF RURAL DEVELOPMENT
OPERATIONAL GUIDELINES: PRADHAN MANTRI AWAS YOJANA - GRAMIN (PMAY-G)

1. SCHEME OVERVIEW & OBJECTIVE
Pradhan Mantri Awas Yojana - Gramin (PMAY-G) aims to provide a pucca house with basic amenities (piped drinking water, electricity connection, clean cooking gas under PMUY, and toilet facility under Swachh Bharat Mission) to all houseless households and families living in kutcha and dilapidated houses in rural areas.

2. FINANCIAL ASSISTANCE DETAILS
- Plain Areas: Unit assistance of INR 1,20,000 (1.20 Lakh) per house.
- Hilly States, Difficult Areas, and IAP/LWE Districts: Unit assistance of INR 130,000 (1.30 Lakh) per house (covers Himalayan states, North Eastern states, UTs of J&K and Ladakh, and Integrated Action Plan districts).
- Additional Supplementary Benefits:
  * Unskilled labour wages of 90 to 95 person-days under MGNREGS (approx. INR 25,000).
  * Financial assistance of INR 12,000 for toilet construction via Swachh Bharat Mission - Gramin (SBM-G).
  * Total effective benefit per rural household: up to INR 1,60,000+.
- House Design: Minimum carpet area of 25 sq. metres including a dedicated hygienic cooking space.

3. ELIGIBILITY CRITERIA & BENEFICIARY SELECTION
- Identification based on the SECC 2011 Permanent Wait List (PWL) and Awaas+ survey.
- Priority given to:
  * Houseless rural families.
  * Families living in zero, one, or two-room houses with kutcha wall and kutcha roof.
  * Vulnerable tribal groups (PVTG), SC/ST households, widows, and families of defense personnel killed in action.
  * Physically challenged persons and destitute persons.

4. EXCLUSIONS (WHO CANNOT APPLY)
- Households owning motorized two/three/four wheelers, tractors, or mechanized agricultural equipment.
- Households having members who are regular Government employees or drawing pensions.
- Households with any family member paying income tax or professional tax.
- Households owning 2.5 acres or more of irrigated land with at least one irrigation equipment or 5 acres of unirrigated land.
- Households with a monthly income exceeding INR 15,000.

5. APPLICATION AND RELEASE OF FUNDS
- Selection is routed through Gram Sabha validation.
- Direct registration via AwaasApp by local Block Development Officers (BDO) and Gram Panchayat functionaries.
- Geotagged Fund Releases: Financial installments are credited directly to the beneficiary's bank account in 3 to 4 installments linked to physical construction stages (Plinth, Lintel, Roof, and Completion) validated via geo-tagged photographs.

6. HELPLINE AND CONTACT DETAILS
- PMAY-G Toll-Free Numbers: 1800-11-6446, 1800-11-3377
- Support Email: support-pmayg@gov.in
- Official Portal: https://pmayg.nic.in
"""
    },
    {
        "filename": "sukanya_samriddhi.pdf",
        "txt_filename": "sukanya_samriddhi.txt",
        "title": "Sukanya Samriddhi Yojana (SSY) - Beti Bachao Beti Padhao",
        "ministry": "Ministry of Finance & Ministry of Women and Child Development",
        "category": "Women & Child Development",
        "content": """
GOVERNMENT OF INDIA - MINISTRY OF FINANCE (DEPARTMENT OF ECONOMIC AFFAIRS)
SMALL SAVINGS SCHEME: SUKANYA SAMRIDDHI ACCOUNT RULES

1. SCHEME OVERVIEW & OBJECTIVE
Sukanya Samriddhi Yojana (SSY) is a government-backed small savings scheme launched under the 'Beti Bachao, Beti Padhao' campaign. It is designed to encourage parents and legal guardians to build a dedicated financial corpus for the higher education and marriage expenses of female children.

2. ACCOUNT OPENING & ELIGIBILITY
- Eligible Account Holder: A girl child who is an Indian resident.
- Age Limit: Account can be opened by the parent or legal guardian from the birth of the girl child until she attains the age of 10 years.
- Limit per Family: Maximum of 2 accounts per family (one for each girl child). Exception: Up to 3 accounts permitted in the case of twin/triplet girl children born in the first or second birth, supported by medical birth certificates.
- Account Operation: Operated by parent/guardian until the girl child attains 18 years of age, after which the girl child operates the account herself.

3. DEPOSIT LIMITS & HIGH INTEREST RATE
- Minimum Annual Deposit: INR 250 per financial year.
- Maximum Annual Deposit: INR 1,50,000 (1.5 Lakh) per financial year.
- Deposit Period: Deposits can be made for a maximum period of 15 years from the date of account opening.
- Current Sovereign Interest Rate: 8.2% per annum (compounded annually), reviewed quarterly by the Government of India.
- Default Penalty: If minimum deposit of INR 250 is not paid in a year, the account becomes default and can be regularized with a penalty of INR 50 per defaulted year plus minimum deposit.

4. MATURITY, PARTIAL WITHDRAWAL & TAX BENEFITS (EEE STATUS)
- Maturity Period: The account matures after completion of 21 years from the date of opening, or at the time of marriage of the girl child after she turns 18 years, whichever is earlier.
- Partial Withdrawal: Up to 50% of the account balance at the end of the preceding financial year can be withdrawn for the purpose of higher education of the girl child after she passes 10th standard or turns 18 years.
- Triple Tax Exemption (EEE Status under Income Tax Act, 1961):
  * Deposit amount qualifies for tax deduction under Section 80C (up to INR 1.5 Lakhs).
  * The interest accrued is 100% tax-free.
  * The entire maturity/withdrawal amount is completely tax-exempt.

5. HOW TO OPEN AN ACCOUNT
- Where to Open: Any Post Office branch or authorized commercial bank (SBI, PNB, BoB, HDFC, ICICI, Canara Bank, Axis Bank, etc.).
- Required Documents:
  1. Sukanya Samriddhi Account Opening Form.
  2. Birth Certificate of the girl child (issued by municipal authority/hospital).
  3. Identity and Address Proof of the parent/guardian (Aadhaar Card, PAN Card, Passport, Voter ID).
  4. Recent passport-sized photograph of girl child and guardian.

6. HELPLINE & INFORMATION
- National Savings Institute Portal: https://www.nsiindia.gov.in
- India Post Customer Care: 1800-266-6868
- Department of Economic Affairs: https://dea.gov.in
"""
    },
    {
        "filename": "pm_mudra_yojana.pdf",
        "txt_filename": "pm_mudra_yojana.txt",
        "title": "Pradhan Mantri Mudra Yojana (PMMY) - Micro-Loans Scheme",
        "ministry": "Ministry of Finance, Department of Financial Services",
        "category": "Financial Inclusion & Micro-Loans",
        "content": """
GOVERNMENT OF INDIA - DEPARTMENT OF FINANCIAL SERVICES
OPERATIONAL POLICY: PRADHAN MANTRI MUDRA YOJANA (PMMY)

1. SCHEME OVERVIEW & OBJECTIVE
Pradhan Mantri MUDRA (Micro Units Development & Refinance Agency) Yojana provides collateral-free institutional credit up to INR 20 Lakhs (enhanced from INR 10 Lakhs in Union Budget) to non-corporate, non-farm micro and small enterprises. It aims to 'fund the unfunded' and spur self-employment in manufacturing, processing, trading, and services.

2. LOAN CATEGORIES & TIERS
MUDRA loans are structured into four progressive stages reflecting the funding requirements of the enterprise:
1. SHISHU: Loans up to INR 50,000 (Designed for startups, micro-vendors, roadside artisans, and new micro-ventures).
2. KISHORE: Loans above INR 50,000 and up to INR 5,00,000 (Designed for established micro-enterprises looking to purchase machinery, equipment, raw material, or stock).
3. TARUN: Loans above INR 5,00,000 and up to INR 10,00,000 (For expanding businesses needing capital).
4. TARUN PLUS: Loans from INR 10,00,000 up to INR 20,00,000 for entrepreneurs who have successfully repaid previous Tarun loans under the Credit Guarantee Fund for Micro Units (CGFMU).

3. KEY FEATURES & ADVANTAGES
- Zero Collateral: No collateral security or third-party guarantee is required for any MUDRA loan.
- Zero Processing Fee: No processing fees or upfront charges for Shishu and Kishore category loans.
- Repayment Tenor: Flexible repayment tenure ranging from 3 to 5 years (can extend up to 7 years based on cash flow).
- MUDRA Card: Beneficiaries are issued a RuPay debit card with an approved cash credit limit for working capital management and anytime ATM withdrawals.

4. ELIGIBILITY CRITERIA
- Any Indian citizen who has a viable business plan for a non-farm income-generating activity in manufacturing, trading, or service sectors.
- Activities covered: Food processing units, handicraft artisans, repair shops, garment shops, transport operators (auto, taxi, e-rickshaws, small goods vehicles), salon and beauty parlors, dry cleaners, tuition centers, agricultural allied activities (poultry, dairy, beekeeping, fishery).
- Applicant must not be a defaulter to any bank or financial institution and must have a clean credit track record.

5. APPLICATION PROCESS
- Online Application: Apply through the unified portal 'Udyamimitra' (https://www.udyamimitra.in) or 'JanSamarth' portal (https://www.jansamarth.in).
- Offline Application: Directly approach any Public Sector Bank, Private Commercial Bank, Regional Rural Bank (RRB), Small Finance Bank (SFB), or Micro Finance Institution (MFI).
- Required Documents:
  1. Identity Proof (Aadhaar, PAN, Voter ID, Driving License).
  2. Proof of Residence (Electricity bill, Ration card, Aadhaar).
  3. Business Registration / Trade License / Udyam Registration (for Kishore/Tarun).
  4. Quotation of machinery/items to be purchased.
  5. Last 6 months bank statement.
  6. Passport size photographs.

6. HELPLINE NUMBERS
- National Toll-Free MUDRA Helpline: 1800-180-1111 / 1800-11-0001
- Official Website: https://www.mudra.org.in
"""
    },
    {
        "filename": "atal_pension_yojana.pdf",
        "txt_filename": "atal_pension_yojana.txt",
        "title": "Atal Pension Yojana (APY) - Universal Social Security",
        "ministry": "Ministry of Finance / Pension Fund Regulatory and Development Authority (PFRDA)",
        "category": "Social Security & Pensions",
        "content": """
GOVERNMENT OF INDIA - PENSION FUND REGULATORY AND DEVELOPMENT AUTHORITY (PFRDA)
SCHEME GUIDELINES: ATAL PENSION YOJANA (APY)

1. SCHEME OVERVIEW & OBJECTIVE
Atal Pension Yojana (APY) is a flagship social security scheme designed to create a universal pension system for all Indian citizens, particularly targeting unorganized sector workers (maids, drivers, daily wage labourers, construction workers, agricultural workers, street vendors) who have no access to formal institutional retirement benefits.

2. GUARANTEED PENSION TIERS & BENEFITS
- Guaranteed Monthly Pension: Subscribers receive a fixed monthly pension of INR 1,000, INR 2,000, INR 3,000, INR 4,000, or INR 5,000 after attaining 60 years of age, depending on their monthly contribution amount and entry age.
- Lifetime Benefit: The pension is paid for the subscriber's entire lifetime.
- Spouse Benefit: Upon the subscriber's death, the exact same monthly pension amount continues to be paid to the surviving spouse for their lifetime.
- Return of Wealth to Nominee: Upon the demise of both subscriber and spouse, the entire accumulated pension wealth (corpus up to INR 8.5 Lakhs for INR 5,000 tier) is handed over to the nominee.

3. ELIGIBILITY & AGE LIMITS
- Entry Age: Open to all Indian citizens aged between 18 and 40 years.
- Contribution Period: Minimum contribution period is 20 years (from age 18 to 40 until reaching 60 years).
- Bank Account: Must hold an individual savings bank account or post office savings account with auto-debit facility.
- Income Tax Rule: Any citizen who is or has been an Income Tax payer under the Income Tax Act is NOT eligible to join APY (rule effective from October 1, 2022).

4. CONTRIBUTION EXAMPLES (MONTHLY PREMIUM)
For an entry age of 18 years:
- For INR 1,000 monthly pension: Monthly contribution is INR 42.
- For INR 5,000 monthly pension: Monthly contribution is INR 210.
For an entry age of 30 years:
- For INR 1,000 monthly pension: Monthly contribution is INR 116.
- For INR 5,000 monthly pension: Monthly contribution is INR 577.
For an entry age of 40 years:
- For INR 1,000 monthly pension: Monthly contribution is INR 291.
- For INR 5,000 monthly pension: Monthly contribution is INR 1,454.

5. ENROLLMENT PROCEDURE
- Auto-Debit Mode: Visit the bank or post office branch where you have a savings account. Fill the APY registration form, choose the desired pension tier (INR 1,000 - 5,000), and link Aadhaar.
- Online Enrollment: Available through NetBanking or mobile banking apps of all major banks.
- Contribution Frequency: Monthly, Quarterly, or Half-Yearly auto-debit.

6. CONTACT & GRIEVANCE
- PFRDA Toll-Free Helpline: 1800-110-069
- CRA Helpline (NSDL/Protean): 1800-222-080
- APY Portal: https://www.npscra.nsdl.co.in or https://www.pfrda.org.in
"""
    },
    {
        "filename": "pm_ujjwala_yojana.pdf",
        "txt_filename": "pm_ujjwala_yojana.txt",
        "title": "Pradhan Mantri Ujjwala Yojana 2.0 (PMUY) - Clean Cooking LPG",
        "ministry": "Ministry of Petroleum and Natural Gas, Government of India",
        "category": "Women & Child Development",
        "content": """
GOVERNMENT OF INDIA - MINISTRY OF PETROLEUM AND NATURAL GAS
OPERATIONAL GUIDELINES: PRADHAN MANTRI UJJWALA YOJANA 2.0 (PMUY)

1. SCHEME OVERVIEW & OBJECTIVE
Pradhan Mantri Ujjwala Yojana (PMUY) provides clean cooking fuel (LPG) connections to women from below-poverty-line (BPL) and economically disadvantaged households across India. The objective is to eliminate indoor air pollution caused by burning firewood, coal, and cow-dung cakes, thereby protecting the health of women and young children.

2. FINANCIAL ASSISTANCE & UJJWALA 2.0 BENEFITS
- Free LPG Connection: Complete financial assistance of INR 1,600 per connection provided by the Central Government.
- What is Included at Zero Cost to the Beneficiary:
  1. Security deposit of 14.2 kg domestic LPG cylinder (or 5 kg cylinder in remote hilly terrain).
  2. Pressure regulator, safety hose pipe (Suraksha hose), and domestic gas consumer card (DGCC booklet).
  3. Inspection, installation, and demonstration charges.
- First Refill & Stove: In Ujjwala 2.0, the first LPG cylinder refill AND a free two-burner hotplate (gas stove) are provided completely free of cost to the beneficiary.
- Targeted Subsidy: Targeted subsidy of INR 300 per 14.2 kg cylinder (up to 12 refills per financial year) credited directly to the beneficiary's bank account via DBT-PAHAL.

3. ELIGIBILITY CRITERIA
- Applicant must be an adult female (aged 18 years or above).
- Applicant must belong to an eligible vulnerable household:
  * SC / ST households.
  * Beneficiaries of Pradhan Mantri Awas Yojana (Gramin).
  * Antyodaya Anna Yojana (AAY) ration card holders.
  * Forest dwellers, Most Backward Classes (MBC), Tea and Ex-Tea Garden tribes.
  * People residing in islands and river islands.
  * Any poor rural/urban household having 14-point declaration under SECC/Ration database.
- Strict Rule: There must be no existing LPG connection in the same household in the name of any family member.

4. REQUIRED DOCUMENTS
1. Aadhaar card of the applicant as proof of Identity and Address.
2. Ration Card issued by State Government showing family composition (or self-declaration for migrant families in Ujjwala 2.0).
3. Aadhaar numbers of all adult family members listed in the ration card.
4. Active Bank Account details (Bank Passbook copy / IFSC code).
5. Supplementary KYC form.

5. HOW TO APPLY
- Online Mode: Apply at the official portal https://www.pmuy.gov.in under 'Apply for New Ujjwala 2.0 Connection'. Choose Indian Oil (Indane), Bharat Petroleum (BharatGas), or Hindustan Petroleum (HP Gas).
- Offline Mode: Submit the filled application form and KYC documents at the nearest LPG distributor agency. Migrant workers do not need to provide local address proof; a self-declaration is sufficient.

6. HELPLINE & SUPPORT
- Ujjwala Toll-Free Helpline: 1800-266-6696 / 1800-233-3555
- PMUY Emergency Helpline: 1906 (24x7 LPG Leakage Helpline)
- Official Portal: https://www.pmuy.gov.in
"""
    },
    {
        "filename": "national_scholarship.pdf",
        "txt_filename": "national_scholarship.txt",
        "title": "National Post-Matric Scholarship Scheme for Higher Education",
        "ministry": "Ministry of Social Justice & Empowerment / Ministry of Tribal Affairs / Ministry of Minority Affairs",
        "category": "Education & Scholarships",
        "content": """
GOVERNMENT OF INDIA - MINISTRY OF SOCIAL JUSTICE & EMPOWERMENT
CENTRAL SCHOLARSHIP SCHEME: POST-MATRIC SCHOLARSHIPS FOR SC/ST/OBC/EBC STUDENTS

1. SCHEME OVERVIEW & OBJECTIVE
The Post-Matric Scholarship Scheme is a Centrally Sponsored Scheme implemented through State Governments and UT Administrations. The scheme provides financial assistance to students belonging to Scheduled Castes (SC), Scheduled Tribes (ST), Other Backward Classes (OBC), and Economically Backward Classes (EBC) pursuing post-matriculation or post-secondary education to complete their higher education without financial distress.

2. SCHOLARSHIP COMPONENTS & FINANCIAL BENEFIT
The scholarship covers the complete educational expenditure through Direct Benefit Transfer (DBT):
- Compulsory Non-Refundable Course Fees: Tuition fees, library fees, exam fees, and lab charges charged by recognized government/private colleges and universities are reimbursed 100%.
- Monthly Maintenance Allowance:
  * Group 1 (Medical, Engineering, Management, Postgraduate Professional degrees): Up to INR 1,200/month for day scholars and INR 13,500/year for hostellers.
  * Group 2 (Professional Degree/Diploma, Pharmacy, Nursing, Law): Up to INR 820/month for day scholars and INR 9,500/year for hostellers.
  * Group 3 (Undergraduate and General Courses B.A./B.Sc/B.Com): Up to INR 570/month for day scholars and INR 6,000/year for hostellers.
  * Group 4 (Class 11 & 12, ITI, Polytechnic): Up to INR 380/month for day scholars and INR 4,000/year for hostellers.
- Additional Allowances: Special allowances for visually challenged and differently-abled students (reader allowance, escort allowance, study tour charges).

3. ELIGIBILITY CRITERIA
- Nationality: Must be a citizen of India.
- Category: Must belong to SC, ST, OBC, EBC, or DNT communities.
- Academic Requirement: Must have passed matriculation (Class 10th) or secondary examination from a recognized Board/University.
- Family Income Ceiling:
  * For SC / ST candidates: Total annual family income from all sources must not exceed INR 2,50,000 (2.5 Lakhs) per annum.
  * For OBC / EBC candidates: Total annual family income must not exceed INR 1,50,000 to INR 2,50,000 per annum depending on state guidelines.
- Condition: Student must not be receiving any other government scholarship or stipend simultaneously for the same course.

4. APPLICATION PROCESS VIA NATIONAL SCHOLARSHIP PORTAL (NSP)
- Portal: All applications are routed through the unified National Scholarship Portal (https://scholarships.gov.in).
- Application Steps:
  1. Student registers on NSP with Aadhaar number and generates a One-Time Registration (OTR) ID.
  2. Fill the Post-Matric Scholarship Application Form and upload required certificates.
  3. Verification: Level 1 verification by the College/Institute Nodal Officer (INO), followed by Level 2 verification by District Nodal Officer (DNO).
  4. Direct Benefit Transfer: Funds disbursed via Aadhaar Payment Bridge (APB) directly to student's bank account.
- Mandatory Documents:
  * Community / Caste Certificate issued by competent revenue authority.
  * Income Certificate for the current financial year.
  * Class 10th Marksheet and Previous Exam Marksheet.
  * Fee Receipt of current course admission.
  * Aadhaar Card linked with active bank account.

5. HELPLINE & ESCALATION
- NSP National Helpdesk: 0120-6619540
- Support Email: helpdesk@nsp.gov.in
- Official Portal: https://scholarships.gov.in
"""
    }
]

def generate_policy_files():
    """Generates both .txt and .pdf policy files in the POLICIES_DIR."""
    POLICIES_DIR.mkdir(parents=True, exist_ok=True)
    
    # Try importing reportlab for PDF generation
    try:
        from reportlab.lib.pagesizes import letter
        from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer
        from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
        from reportlab.lib import colors
        has_reportlab = True
    except ImportError:
        has_reportlab = False

    created_files = []

    for doc in SCHEME_DOCS:
        # Write .txt version
        txt_path = POLICIES_DIR / doc["txt_filename"]
        with open(txt_path, "w", encoding="utf-8") as f:
            f.write(f"TITLE: {doc['title']}\n")
            f.write(f"MINISTRY: {doc['ministry']}\n")
            f.write(f"CATEGORY: {doc['category']}\n\n")
            f.write(doc["content"].strip())
        created_files.append(str(txt_path))

        # Write .pdf version if reportlab is available
        pdf_path = POLICIES_DIR / doc["filename"]
        if has_reportlab:
            try:
                pdf = SimpleDocTemplate(str(pdf_path), pagesize=letter, rightMargin=40, leftMargin=40, topMargin=40, bottomMargin=40)
                styles = getSampleStyleSheet()
                title_style = ParagraphStyle(
                    'DocTitle',
                    parent=styles['Heading1'],
                    fontSize=14,
                    leading=18,
                    textColor=colors.HexColor('#1E3A8A'),
                    spaceAfter=8
                )
                subtitle_style = ParagraphStyle(
                    'DocSubtitle',
                    parent=styles['Heading3'],
                    fontSize=10,
                    leading=14,
                    textColor=colors.HexColor('#4B5563'),
                    spaceAfter=12
                )
                body_style = ParagraphStyle(
                    'DocBody',
                    parent=styles['Normal'],
                    fontSize=9,
                    leading=13,
                    textColor=colors.HexColor('#1F2937'),
                    spaceAfter=6
                )

                story = []
                story.append(Paragraph(doc["title"], title_style))
                story.append(Paragraph(f"<b>Ministry:</b> {doc['ministry']} | <b>Category:</b> {doc['category']}", subtitle_style))
                story.append(Spacer(1, 10))

                for paragraph_text in doc["content"].strip().split("\n\n"):
                    clean_text = paragraph_text.replace("\n", "<br/>")
                    story.append(Paragraph(clean_text, body_style))
                    story.append(Spacer(1, 4))

                pdf.build(story)
                created_files.append(str(pdf_path))
            except Exception as e:
                print(f"Error creating PDF {pdf_path}: {e}")
        else:
            # If reportlab not available, txt file will be used by loader
            pass

    return created_files

if __name__ == "__main__":
    files = generate_policy_files()
    print(f"Successfully generated {len(files)} policy documents in {POLICIES_DIR}")
