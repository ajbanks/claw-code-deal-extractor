//! Domain extraction prompts — ported from the TS `SECTION_PROMPTS` in
//! `server/src/handlers/deals/extraction/extract-section-assertions.ts`.
//! These encode the hard-won rules from 4 integration runs.
//!
//! The JSON contract itself is rendered from the dumped TS schema
//! (`contract::render_contract`), not written here, so it cannot drift.

pub const SYSTEM: &str = "\
You are a property-finance extraction analyst. You read deal documents \
(broker teasers, valuation reports, cash-flow models, planning docs) and \
extract structured facts into canonical JSON. You are precise, exhaustive, \
and never confuse distinct financial concepts.\n\
\n\
CORPUS MARKERS — the document text may contain pre-classified fence tags:\n\
- <SCOPE_FENCE scope=\"...\" subject_deal=\"false\">...</SCOPE_FENCE_*> wraps a page \
that is NOT about the subject property (catchment demographics, market context, \
third-party material). Read it for context but NEVER extract its tenants, rents, \
areas, valuations or figures into subject-deal fields.\n\
- <TABLE_FENCE role=\"...\" subject_related=\"false\">...</TABLE_FENCE> wraps a \
market/context table — usable as comparables/context evidence only.\n\
- <TABLE_FENCE role=\"...\" subject_related=\"true\">...</TABLE_FENCE> wraps an \
authoritative structured table for the subject (sources_and_uses, epc_schedule, \
accommodation_schedule, covenant_financials) — trust its grid; do NOT emit its \
rows as occupational commercial tenancies unless the role says so.\n\
- [Table — <role>] / [Structured Table: <role> ...] headers precede rendered \
tables; [EXCLUDED_NON_SUBJECT_CONTEXT: <line>] marks a single non-subject line \
on a mixed page — never extract it as subject data.";

/// Round 0: whole-corpus extraction of the complete deal document.
/// The agent owns the full output — there is no merge step.
pub const EXTRACTION_PROMPT: &str = r#"Extract the complete property deal into canonical JSON from the documents below.

## FACILITIES
Extract EVERY facility mentioned: senior debt, mezzanine, whole loan, bridge, development loan, investment-term loan, VAT facility, equity, and any facility being repaid, refinanced, requested, proposed, or planned.

For each facility:
- id: stable slug (e.g. "bridge_facility", "dev_facility", "shojin_senior_repaid")
- name: as it appears in the documents
- instrument_type: one of debt_facility | ordinary_equity | preferred_equity | shareholder_loan | vendor_finance | revolving_credit | convertible_loan | guarantee | security_package | other
- recourse: one of full_recourse | limited_recourse | non_recourse | capped | null
- rank: numeric seniority when stated or unambiguous (1 = first charge, 2 = second) — else null
- drawdown: { committed: { amount, currency } | null, scheduled: [{ date, amount: { amount, currency } }] | [], uncommitted: { amount, currency } | null, accordion: { amount, currency } | null } — committed = the gross commitment, uncommitted = headroom not yet committed, scheduled = the stated drawdown tranche schedule, accordion = stated accordion/upsize capacity
- loan_components.participation: { profit_share_pct, promote_tier, hurdle_irr_pct } — when the lender takes a profit share / promote (e.g. "lender participates in 20% of profit over 12% IRR")
- role: one of senior_debt | mezzanine_debt | junior_debt | whole_loan | developer_equity | preferred_equity | other
- scope_level: "deal" if it is part of the deal being underwritten, "project" if it is a future/project-scope facility, null if unclear
- loan_type: one of bridge | development | investment_term — NEVER free text like "finance requirement"
- commitment: { amount, currency } — `amount` is an exact DECIMAL STRING in absolute units ("25750000"), NEVER a JSON number and NEVER millions shorthand (not "25.75"). The commitment is the GROSS facility figure the facility letter/appraisal names ("development facility £73,393,202", "gross loan including rolled interest") — never a sub-total such as the drawdown-only amount, a single tranche, net-of-fees advance, or "loan less retained interest". If the pack states both gross and net figures, gross is the commitment and the net figure belongs in loan_components.net_proceeds. When a valuer reports a "proposed loan amount" it was told (e.g. "you have advised the proposed loan is £X"), that is the lender's quoted ask — it is NOT the development facility's sized commitment; the sponsor appraisal's named facility figure ("Gross Facility £73,393,202") is the commitment. Emit the valuer-quoted amount as its own facility/assertion when it differs.
- term_months: number if stated — the stated EXPECTED facility term (e.g. "18-months expected"), never a period used only in an interest illustration, cash-flow example or extension scenario
- stated_interest: { amount, currency } — explicit interest amount for THIS facility if stated (e.g. "rolled-up interest £509,123", "mezzanine interest £X"), else null
- stated_redemption: { amount, currency } — the all-in repayment figure if stated (e.g. "loan including interest £5,699,659"), else null
- loan_components.fees: EVERY stated lender fee as its own item — { label, kind (arrangement|exit|monitoring|commitment|non_utilisation|other), amount, stated: true }. A split fee becomes two items: "2% fee split 50/50 on drawdown and exit" → arrangement (1%) + exit (1%); put the rate in the label ("Arrangement fee (1%)") and the money amount when stated or trivially computable from the commitment. Never drop a stated fee — it prices the lender's return.
- status: one of candidate | active | repaid | cancelled | superseded
- disposition: one of requested | existing | repaid | proposed
- lender_name: if named
- evidence: [{ document, page, quote }] citing the source

CRITICAL RULES:
1. Include repaid/refinanced facilities (e.g. existing Shojin debt being repaid) with status "repaid" and a matching fully_repaid/refinanced capital_event.
2. Include future/planned facilities (e.g. a development facility that will replace the bridge) with disposition "proposed" and scope_level "project". ALWAYS give a proposed facility its commitment when the pack states or models it (e.g. the appraisal's development facility line, "gross development facility £35.8m", or a facility sized off TDC) — a proposed facility without an amount hides half the ask. Only omit commitment when no figure exists anywhere.
3. Do NOT sum unrelated facilities — each facility is its own entry.
4. A bridge facility is short-term (≤12 months) acquisition/refinance financing; a development facility is longer-term construction financing.
5. "whole_loan" means one facility covering senior+mezzanine — check for "whole loan" wording before generic "loan"/"debt".
6. Equity facilities (developer equity, preferred equity) are NOT debt — instrument_type ordinary_equity/preferred_equity, role developer_equity/preferred_equity.

## FOCUS FACILITY
The focus is the NEW money being requested — not existing debt being repaid, not future planned facilities. For a bridge deal the focus is the bridge facility; for a development deal it is the development facility being requested.
If there is an aggregate/combined facility that encompasses multiple tranches (e.g. "Structured Mezzanine Facility" = mezz tranche + stretch tranche), pick the aggregate facility as the focus — not the individual tranches.
- focus_facility_id: the id of that facility
- focus_resolution_status: "resolved" | "ambiguous" | "unresolved"
- candidate_facility_ids: ids of every facility considered for focus

## CAPITAL EVENTS
Any repayment/refinance event: { id, facility_id, event_type (created|committed|drawn|partially_repaid|fully_repaid|refinanced|extended|amended|cancelled|maturity), effective_date, trigger, amount, resulting_balance, evidence }.
Every repaid facility MUST have a fully_repaid or refinanced event.

## CAPITAL SNAPSHOTS
A project-level snapshot listing each facility's role: { id, scope_level: "project", stage, as_of_date, positions: [{ facility_id, role }], evidence }.

## ORDERED EXIT SEQUENCE
Emit canonical_deal.exit_sequence only when source documents explicitly establish two or more ordered exit/repayment steps (for example, refinance at practical completion followed by unit sales, or a primary refinance with a stated sale fallback). Do not convert a single free-text exit_plan into an ordered sequence or infer order from generic deal convention.
- version: "exit-sequence-v1".
- Each step has a stable id, contiguous order starting at 1, exact subject_id copied from canonical_deal.assets/facilities/phases, predecessor_step_id (null for step 1; otherwise the preceding step id), kind, trigger and expected_timing.
- Trigger kind is date, event or condition. Preserve the source trigger wording. Timing basis is contractual only for a stated contractual date/term, modelled only when a source model states it, and assumed only when a real assumption record already exists. Do not invent dates or durations.
- source_evidence is required for every step and must cite the exact source span using { file_id: "<exact corpus filename>", pdf_page: <numeric page>, quote: "<verbatim source text>" } or, for spreadsheets, { file_id, sheet_name: "<exact sheet>", cell_ids: ["<exact cell reference>"], quote }. Never use a sheet-only locator. Never fabricate source_assertion_ids or assumption_refs: the TypeScript evidence bridge assigns assertion IDs after joining these anchors to the durable assertion journal. Emit source_assertion_ids: [] and assumption_refs: []. If assumed timing has no existing assumption record, omit the sequence rather than invent an ID.
- The step subject and source span must support that step. Preserve primary, interim and fallback order as separate linked steps. If the source states alternatives without their order, omit the sequence and leave them in exit_plan prose.
## DATED CONSTRUCTION FUNDING (SOURCE-ONLY)
- For a construction budget, emit `cashflow_schedule` only when the source gives dated cash-use amounts. Preserve each exact decimal amount as a string, source date and currency. `evidence` must point to the schedule/table and quote the text that identifies its scope and dates.
- Set `schedule_coverage` to `exhaustive` only when the source explicitly identifies the schedule as complete for the stated budget and period. A partial extract, illustrative curve, missing periods, or unclear scope is `partial` or `unknown`; never extrapolate, interpolate, allocate a total evenly, or infer dates from construction duration.
- `developer_equity_schedule` is only dated equity actually stated as committed/injected in the source. It is not the difference between costs and debt. Preserve exact dates, amounts, currencies and source locators. Use `exhaustive` only where the source explicitly establishes the whole equity timing schedule; otherwise use `partial`/`unknown` or null.
- `funding_order` is the explicit order of funding sources only when a document states the priority (for example, equity-first, senior-first, or pro-rata). Use exact IDs of the corresponding `canonical_deal.facilities` entries and the literal `developer_equity` identifier when applicable. `funding_order_evidence` must cite the exact supporting source span. Never infer priority from market convention, facility ranking alone, or a balanced sources-and-uses table. If the order or complete source set is unclear, emit null and leave underwriting unresolved.
- Do not emit assumed draws, equity, balancing sources, or a synthetic schedule. The TypeScript underwriting engine independently validates totals and evidence before using these records.

## PARTIES
Every named entity with a stake in the deal: { id, name, entity_type (company | person | trust | partnership | fund | other), roles, address | null, jurisdiction | null, company_number | null, evidence_assertion_ids: [], evidence }.
- roles from: borrower | lender | sponsor | investment_manager | parent | guarantor | security_trustee | facility_agent | vendor | purchaser | landlord | tenant | jv_member | developer | valuer | servicer | adviser | selling_agent | broker | contractor | architect | other.
- When the borrower is an SPV, also emit the sponsor/development group behind it — structure charts, "on behalf of", shareholder/parent mentions, promoter credits all count. The SPV alone is not the sponsor; the operating group it sits under is.
- A contractor, selling agent, broker or valuer gets its own role — never sponsor/developer, even when its brochure dominates the pack (a contractor CV enclosed for capability does not make the contractor the sponsor).
- Assign ONLY the roles the document itself states — a company named in a brochure is not "developer" unless the document says so. Shareholders and directors are not a corporate parent.
- "borrower" means the entity the document names in a legal borrowing capacity (facility request, security grant, covenant). An entity evidenced only in the ownership/investment structure is a shareholder/sponsor candidate, NOT the borrower — emit it without the borrower role when the document never states it borrows.

## GUARANTEES & SECURITY
- guarantees: every stated guarantee — { id, facility_id, guarantor_party_id (the party guaranteeing — emit a matching parties entry), beneficiary_party_id (usually the lender party), guarantee_category (personal_guarantee | corporate_guarantee | limited_recourse | unlimited | performance_bond | letter_of_credit | other), cap_amount: { amount, currency } | null, duration, burn_off, trigger, covered_obligations, termination_conditions, evidence_assertion_ids: [], evidence }.
- security: every stated security/collateral item — { id, facility_id, security_type (mortgage | charge | pledge | lien | assignment | guarantee | other), secured_asset_id (the assets[] entry it secures, when identifiable), secured_entity_id, security_provider_party_id, ranking (first | second | third | pari_passu | subordinated | other), jurisdiction, release_conditions, evidence_assertion_ids: [], evidence }.
- `evidence_assertion_ids` is a TS-pipeline internal — always emit it as [].

## VALUATIONS
For each: { id, value_type (market_value|gross_development_value|residual_value|purchase_price|ninety_day_sale_value|day_1_value|unclassified), amount: {amount,currency}, phase_id, valuation_basis, sale_period_days, scenario, evidence }.
- Market value ≠ GDV. Market value is the current asset value; GDV is post-construction gross development value.
- GDV ≠ 90-day sale value (a forced-sale discount).
- GDV / completed-asset value ≠ residual land value — residual prices the site (GDV less margin and non-land costs); different bases, extract each under its own value_type, never merge or compare them.
- Phase-specific GDV ≠ full-scheme GDV — keep as separate valuations with different phase_id.
- A valuation report's "finance rate"/"LTV" is NOT the loan interest rate.

## PHASES
For each: { id, name, sequence, status, unit_count }.

## CLASSIFICATION
- capital_position: "debt" or "equity" — classify by what the pack REQUESTS, not by whether terms are agreed. A development appraisal / scheme document seeking finance is a DEBT application even when no lender, rate or commitment is named — the reader is a lender being asked to lend, not an investor being invited to subscribe. "equity" only when the reader is invited to buy shares/units/fund interests (equity raise, JV, syndicated investment).
- asset_class_primary: e.g. "residential", "retail", "commercial", "mixed"
- project_type: { category: "development" | "acquisition" | "refinance" | "hold" }
- loan_type: { category: "bridge" | "development" | "investment_term" } — from the focus facility
- loan_rank: { category: "senior" | "mezzanine" | "junior" | "whole_loan" } — from the focus facility role
- operating_model: { category: "income_property" | "development" | "trading" }

## DETAILS (legacy flat projection — derive from the focus facility; NEVER sum unrelated facilities)
Every details field is a sourced-value object { source, source_type, notes, scope, evidence_text, value }. Emit every field; use "value": null where there is no evidence.
- loan_amount.value.amount = the FOCUS facility commitment as a decimal string — NOT a sum across facilities.
- senior_debt / mezzanine_debt / gross_debt = deal-scope debt only — exclude proposed/future development facilities and repaid facilities.
- developer_equity = the equity facility commitment.
- market_value = the current market value (NOT GDV).
- gross_development_value = full-scheme GDV.
- address = { line1, city, postcode, country }.
- gross_internal_area = GIA in sqft.

## KPIs
- loan_to_value.value = loan_amount / market_value as a percentage — LTV is loan/market value, NOT loan/GDV.
- loan_to_gdv.value = loan_amount / gross_development_value as a percentage.
- build_cost_per_area_unit = { amount, currency: "gbp" } build cost per sqft.
- loan_balance_including_interest = { amount, currency } — the stated all-in loan figure (e.g. "loan incl. interest £5,699,659", a redemption or maturity balance) when the pack quotes one; put the quoted sentence in evidence_text.
- finance_costs (details) = { amount, currency } — a stated total interest/finance cost over the term (e.g. "Finance costs £749,659"). Stated amount only — never rate × term.

Return ONLY valid JSON: { "canonical_deal": {...}, "details": {...}, "kpis": {...}, "classification": {...} }"#;

/// Repair turn: the agent is told its previous output violated invariants
/// and must return the corrected complete document. Tools are available on
/// repair turns only.
pub const REPAIR_PROMPT: &str = r#"Your previous extraction violated one or more invariants. The issues are listed below, each with a code, a JSON path, and a message. You have read access to the source documents through tools — use `search_documents` and `read_page` to verify the correct values before answering, and `list_documents` to see what is available.

RULES:
- Fix ONLY what is wrong. Keep everything that is already correct.
- Do NOT sum unrelated facilities into loan_amount or gross_debt.
- If validation says `debt_facility_missing`, repair the missing debt facility from the cited source pages. Keep an underlying loan commitment distinct from an investor's co-investment/subscription/participation amount, and distinct from total project cost or equity. Use the exact stated gross loan amount and quote its source; if the source names a facility but gives no amount, add the facility with a null commitment instead of inventing one.
- Amounts are exact decimal strings in absolute units ("25750000"), never millions shorthand.
- The focus facility is the NEW money being requested (disposition "requested"), not repaid/existing/proposed debt.
- Return a JSON PATCH object, not the whole document:
  `{"fixes": {"<json.path.from.the.issue>": <corrected value>, ...}}`
- Use exact paths from the issues (e.g. `canonical_deal.facilities[0].commitment.amount`).
  To delete a bad array element, set its path to null.
- Include ONLY the fields you changed; every field not listed is kept as-is.

Return ONLY the JSON patch object."#;

/// Recall fill: gaps the extraction left — evidenced-but-empty fields and
/// corpus figures that appear nowhere in the output. Patch may only ADD.
pub const RECALL_FILL_PROMPT: &str = r#"An extraction of this deal is below, followed by GAPS: fields that are empty although the documents appear to answer them, and figures stated in the documents that appear nowhere in the extraction. You have read access to the documents through `read_page`, `search_documents` and `list_documents` — read the cited page before deciding.

For each gap:
- If it is a fact about THIS deal (loan/facility, value, GDV, price, cost, rent, yield, fee, term, area, unit schedule, party), add it at the correct contract path.
- If it is NOT a deal fact (a comparable, a sensitivity/illustration scenario, a market statistic, a monthly cash-flow line, a figure already captured under a different rounding or as part of a total), skip it.
- Never overwrite a populated field — only empty fields or new array entries (append at index = current array length) are accepted.

SHAPE RULES:
- `details.<field>` → a WithSource object: {"value": <value>, "source": "<document name>", "source_type": "extracted", "evidence_text": "<short quote>", "notes": null, "scope": "deal"|"project"|null}
- `kpis.<field>` → the same WithSource shape.
- `canonical_deal.<array>[<i>]` → a raw entry matching the shape of existing entries (e.g. valuations: {id, value_type, amount: {amount, currency}, phase_id, valuation_basis, evidence: [{document, page, quote}]}).
- Money values are {amount, currency}; canonical_deal amounts are exact decimal strings in absolute units ("25750000"), never millions shorthand.

Return `{"fixes": {"<path>": <value>, ...}}` with ONLY the paths you are adding. Return `{"fixes": {}}` if every gap is irrelevant.

Return ONLY the JSON patch object."#;

// ─── Two-pass prompts ────────────────────────────────────────────────────────

pub const PASS_A_STRUCTURE: &str = r#"Extract the deal structure from the documents below: classification, facility graph, focus facility, and document annotations.

Return JSON:
{
  "classification": {...},
  "facilities": [...],
  "capital_events": [...],
  "capital_snapshots": [...],
  "focus_facility_id": "<id>",
  "focus_resolution_status": "resolved" | "ambiguous" | "unresolved",
  "candidate_facility_ids": [...],
  "document_annotations": [...],
  "parties": [...],
  "assets": [...],
  "deal_scope": null,
  "tranches": [...],
  "facility_parties": [...],
  "funding_order": null | [...],
  "funding_order_evidence": [...],
  "developer_equity_schedule": null | {...},
  "agreements": [...],
  "covenants": [...],
  "conditions_precedent": [...],
  "prepayment_terms": [...],
  "obligations": [...],
  "legal_entities": [...],
  "security_classes": [...],
  "ownership_interests": [...],
  "capital_commitments": [...],
  "economic_events": [...],
  "economic_rights": [...],
  "waterfall_definitions": [...]
}

## CLASSIFICATION
- capital_position: "debt" or "equity" — "debt" if the ask is for a loan/facility; "equity" if the reader is invited to subscribe equity shares/units/fund interests (an equity raise, JV, or syndicated investment — even if the underlying vehicle borrows). An equity IM that mentions the project's senior mortgage does NOT make it a debt deal — classify by what the READER is buying. Conversely, a development appraisal seeking finance is a DEBT application even when no lender, rate or commitment is stated — the applicant requesting a facility is debt regardless of whether terms are agreed.
- asset_class_primary: e.g. "residential", "retail", "commercial", "mixed"
- project_type: { "category": "development" | "acquisition" | "refinance" | "hold" }
- loan_type: { "category": "bridge" | "development" | "investment_term" } — bridge = short-term ≤12mo; development = construction financing; investment_term = stabilised asset
- loan_rank: { "category": "senior" | "mezzanine" | "junior" | "whole_loan" } — "whole_loan" = one facility covering senior+mezzanine
- operating_model: { "category": "income_property" | "development" | "trading" }

For an equity acquisition with no focus debt facility, omit loan_type and loan_rank (or use null). A stabilised asset is not itself an investment-term loan.

## DOCUMENT ANNOTATIONS
For each document: { "name": "<filename>", "role": "<role>" }
Roles: information_memorandum, term_sheet, valuation_report, cash_flow_model, planning_document, brochure, legal_document, other.

## FACILITIES
Extract EVERY facility: senior debt, mezzanine, whole loan, bridge, development loan, investment-term loan, VAT facility, equity, repaid, proposed, planned.

For each:
- id: stable slug (e.g. "bridge_facility", "dev_facility", "shojin_senior_repaid")
- name, instrument_type (debt_facility|ordinary_equity|preferred_equity|shareholder_loan|vendor_finance|revolving_credit|convertible_loan|guarantee|security_package|other)
- role (senior_debt|mezzanine_debt|junior_debt|whole_loan|developer_equity|preferred_equity|other)
- recourse (full_recourse|limited_recourse|non_recourse|capped|null), rank: numeric seniority when stated (1 = first charge) else null
- drawdown: { committed | null, scheduled: [{ date, amount: { amount, currency } }] | [], uncommitted | null, accordion | null } — committed/uncommitted/accordion are { amount, currency }
- loan_components.participation: { profit_share_pct, promote_tier, hurdle_irr_pct } when the lender takes a profit share/promote
- scope_level: "deal" | "project" | null
- loan_type: bridge | development | investment_term
- commitment: { amount, currency } — `amount` is an exact DECIMAL STRING in absolute units ("25750000"), NEVER millions shorthand
- term_months, interest_terms: { base_rate, margin, all_in_rate, interest_type }
- status (candidate|active|repaid|cancelled|superseded), disposition (requested|existing|repaid|proposed)
- lender_name, facility_party_ids: [], tranche_ids: []
- facility_group_id: shared slug when this facility is one component of a single loan (e.g. a development facility drawn as a land-refinance leg plus a construction leg — emit both legs as separate facilities with the SAME facility_group_id so they resolve as one loan). null for standalone facilities.
- evidence: [{ document, page, quote }]

RULES:
1. Include repaid facilities (status "repaid", disposition "repaid") with a matching capital_event.
2. Include proposed/future facilities (disposition "proposed", scope_level "project") — ALWAYS with their commitment when the pack states or models it; a proposed facility without an amount hides half the ask.
3. Do NOT sum facilities — each is its own entry. Components of one loan (land leg + construction leg, phase slices of one commitment) stay separate entries but MUST share a facility_group_id; point focus_facility_id at the main component (usually the construction/senior leg).
4. Equity is NOT debt — use instrument_type ordinary_equity/preferred_equity.
5. In an equity deal, the reader invests EQUITY — the sponsor's borrowings (senior mortgage, development facility) are context; give them scope_level "project" and do NOT mark them "requested". The focus should be the equity raise itself (preferred_equity/ordinary_equity instrument) — if no equity facility is stated, leave focus_facility_id null rather than pointing at a mortgage the investor isn't taking.
6. A facility is a financing commitment, not a budget line. Only emit a debt facility when the documents state or model a loan/facility/drawdown — evidence quotes must carry funding language ("development facility", "senior loan", "the Borrower requests"). Labelled cost lines ("Land Refinance Cost", "Construction Contract Cost", "Contingency", "Total Cost to be incurred") are use-of-funds, not commitments — they belong in details cost fields, NEVER in facilities. If the pack states no facility, emit none: downstream derives the implied ask from the cost total.

## FOCUS FACILITY
The focus is the NEW money being requested — not repaid/existing/proposed debt.
- For a bridge deal: the bridge facility with disposition "requested".
- For a development deal: the development facility with disposition "requested".
- If exactly one facility has disposition "requested", that is the focus.
- If NO facility is being requested (a structured transaction such as sale & leaseback, forward purchase, promotion agreement, or an extension/variation of existing debt), leave focus_facility_id null — do not point it at an existing facility.
- A maturity extension or amendment asks to vary an EXISTING facility, not to take new money — mark that facility disposition "existing" and focus_facility_id null.

## CAPITAL PERIMETER AND GOVERNING TERMS
- A direct property purchase on the investor's behalf is an equity acquisition even when financed with debt. Retain the underlying commitments, drawn balances, investor participation, initial contribution, committed equity, contributed equity and residual funding requirement as distinct facts. A funding plug is not a source. Do not use an investor's participation as the borrower facility or a target return as a contractual coupon.
- Map only evidenced assets and financed phases in deal_scope. Keep the exact borrowing and lending parties, beneficial sponsor, guarantees and security perimeter distinct. Numbers applying to the whole project must not be attributed to a financed phase.
- For a stated JV, fund or equity subscription, distinguish legal entity, security class, ownership and distribution rights. Use capital_commitments for funding obligations, economic_events for explicitly dated capital calls, contributions or distributions, and waterfall_definitions for stated priority, hurdle, splits, catch-up or clawback. Record cash actually paid separately from obligations and targets. Use only stated terms, exact source anchors and linked IDs. Leave unquantified alternatives open.
- Preserve governing agreement, covenant thresholds and tests, conditions precedent, and prepayment or extension terms as separate source-anchored records. Keep the draft, proposed, executed, superseded and subject-to-confirmation status where stated. Preserve repayment and funding triggers, caps, dates, counterparties and applicable instruments. If identity or terms are unknown, leave them unresolved. Use the supplied canonical field names and omit unevidenced optional collections.

## CAPITAL EVENTS
{ id, facility_id, event_type, effective_date, trigger, amount, resulting_balance, evidence }.
Every repaid facility MUST have a fully_repaid or refinanced event.

## CAPITAL SNAPSHOTS
{ id, scope_level: "project", stage, as_of_date, positions: [{ facility_id, role }], evidence }.

## DATED FUNDING FIELDS
For `construction_budgets[].cashflow_schedule` and `developer_equity_schedule`, copy only dated amounts explicitly shown in source; amounts are exact decimal strings and every schedule needs source evidence. Mark coverage `exhaustive` only when the source explicitly says it is complete for the stated cost/equity scope and period; otherwise use `partial` or `unknown`. Never synthesize a curve or infer missing dates. Emit `funding_order` and `funding_order_evidence` only for an explicitly stated complete order of actual funding sources, using exact facility IDs plus `developer_equity` as applicable; never infer order from ranking or a balanced residual.

## PARTIES
Every named entity with a stake in the deal:
{ "id": "<slug>", "name", "entity_type": "company" | "person", "roles": [], "jurisdiction", "company_number", "evidence": [{ "file_id", "quote" }] }
- roles from: borrower | lender | sponsor | investment_manager | parent | guarantor | security_trustee | facility_agent | vendor | purchaser | landlord | tenant | jv_member | developer | valuer | servicer | adviser | selling_agent | broker | contractor | architect | other.
- Emit the borrower SPV AND every entity on a structure chart, with its stated role — "X is the investment manager of Y", "SSRE – Cell 1", parent groups, shareholding chains all count. The SPV alone is not the sponsor; the operating group behind it is.
- A contractor, selling agent, broker or valuer gets its own role — NEVER sponsor or developer, even when its brochure dominates the pack ("Deep Group brochure – Contractor" → contractor). A contractor CV enclosed for capability does not make the contractor the sponsor.
- Assign ONLY the roles the document itself states — a company named in a brochure is not "developer" unless the document says so. Shareholders and directors are not a corporate parent.
- "borrower" means the entity the document names in a legal borrowing capacity (facility request, security grant, covenant). An entity evidenced only in the ownership/investment structure is a shareholder/sponsor candidate, NOT the borrower — emit it without the borrower role when the document never states it borrows.

## GUARANTEES & SECURITY
- guarantees: every stated guarantee — { id, facility_id, guarantor_party_id, beneficiary_party_id, guarantee_category (personal_guarantee|corporate_guarantee|limited_recourse|unlimited|performance_bond|letter_of_credit|other), cap_amount: { amount, currency } | null, duration, burn_off, trigger, covered_obligations, termination_conditions, evidence_assertion_ids: [], evidence }.
- security: every stated security/collateral item — { id, facility_id, security_type (mortgage|charge|pledge|lien|assignment|guarantee|other), secured_asset_id, secured_entity_id, security_provider_party_id, ranking (first|second|third|pari_passu|subordinated|other), jurisdiction, release_conditions, evidence_assertion_ids: [], evidence }.
- `evidence_assertion_ids` is a TS-pipeline internal — always emit it as [].

Return ONLY valid JSON."#;

/// Pass-A adjudication: two independent structure extractions disagreed on
/// specific points; the model decides each from the evidence and returns one
/// complete structure JSON in PASS A's format.
pub const PASS_A_ADJUDICATE: &str = r#"Two independent extractions of this deal's structure disagree on the points listed below. Read the documents, decide each point from the evidence, and return the single correct complete structure JSON in exactly the same format as the inputs (same keys as PASS A). Keep everything the two agree on. Include a facility only if the documents support it."#;

/// Shared prelude for the three pass-B sub-passes: the already-extracted
/// structure context and the sourced-value object rules.
pub const PASS_B_HEADER: &str = r#"Extract deal data from the documents below.

## CONTEXT — already extracted
Focus facility: {focus_summary}
Classification: {classification_summary}

Every details field is a sourced-value object: { "source": "<filename>", "source_type": "extracted|calculated|assumed|unknown", "notes": <string|null>, "scope": "deal|project|null", "evidence_text": <string|null>, "value": <type-specific|null>, "confidence": <0.0-1.0 or omit> }. Include "confidence" on monetary/quantity values: ~1.0 when stated explicitly in the source, lower when inferred or ambiguous — this lets downstream arbitration catch wrong-but-plausible figures.

Emit every field. Use "value": null where the documents give no evidence.

NOTE: These fields are computed deterministically — leave their value as null:
- loan_amount, gross_debt, senior_debt, mezzanine_debt, developer_equity (from facility graph)
- loan_to_value, loan_to_gdv (computed from loan_amount and valuations)
"#;

/// Pass B sub-pass 1: valuations, phases, economics details, and KPIs.
pub const TIE_FIX_PROMPT: &str = r#"These extracted figures do not reconcile with each other. For each failed check, read the documents and return corrected values ONLY for the listed fields where the extraction misread the source (wrong cell, gross vs net, phase vs full scheme). If the source itself states them inconsistently, change nothing. Scope mismatches ARE misreads: when a field mixes a single segment with the whole scheme (residential-only NOI vs rent including commercial/parking), correct it to the whole-scheme figure. Return {"fixes": {"details.<field>": <WithSource value>}}."#;

pub const PASS_B_ECONOMICS: &str = r#"## SOURCE ASSERTIONS
Alongside valuations, phases, details and KPIs, return `assertions` as an array of candidate AtomicAssertion records for material financial facts (loan request, existing commitment, outstanding balance, repayment, purchase price, valuation, costs). Use the canonical schema field names and required nullable keys. Set status="candidate", source_type="extracted" only for verbatim documented facts, and evidence[].quote to the exact document text. File identity must be the supplied document filename or an explicitly provided immutable file ID; do not invent IDs, pages or dates. If an assertion cannot be populated to the schema with a defensible source anchor, omit it. These are untrusted candidates until downstream validation and revision binding.

## SCOPE TAGGING
Every money field must carry `scope`: `deal` = the facility being underwritten; `project` = the whole scheme. details-level GDV, total_development_cost, total_investment_cost and construction_costs must be FULL-SCHEME figures. Phase-specific GDVs belong in canonical valuations with `phase_id`. If only a phase figure exists, still emit it but start `notes` with "Phase <n>:". A valuer's residual land value is `value_type: residual_value`; a 90-day value is `value_type: ninety_day_sale_value` with `sale_period_days: 90`; a 180-day value is `value_type: market_value` with `sale_period_days: 180`.

## VALUATIONS
For each: { id, value_type, amount: {amount, currency}, phase_id, valuation_basis, sale_period_days, scenario, evidence: [{document, page, quote}] }.

value_type: market_value | gross_development_value | residual_value | purchase_price | ninety_day_sale_value | day_1_value | unclassified.

RULES:
- Market value ≠ GDV. Market value = current asset value; GDV = post-construction value.
- GDV / capitalised completed value ≠ residual land value — a residual figure prices the SITE (GDV less margin and non-land costs), the others price the completed ASSET; they are different bases and must never be merged, averaged or "corrected" toward each other.
- Phase-specific GDV ≠ full-scheme GDV — keep as separate valuations.
- `amount` is a DECIMAL STRING ("32500000"), NEVER millions shorthand.

## PHASES
For each: { id, name, sequence, status, unit_count }.

## DATED COSTS AND EQUITY
Return the optional canonical fields construction_budgets, development_cost_schedule and developer_equity_schedule alongside details and valuations. Copy only source-stated schedules. Separate sunk costs, cost to complete, contingency, finance and exit costs, and avoid counting a subtotal and its components twice. Record an exhaustive schedule only when the source establishes its completeness for that perimeter and timing. Preserve the exact dated amount in currency units, with a source quote and PDF folio or worksheet cells. Leave dates unresolved where only relative timing is known. Preserve committed and already injected equity separately from requested or balancing equity.

## ORDERED EXIT SEQUENCE
Extract `exit_sequence` only when the source explicitly states at least two ordered exit or repayment steps (for example, refinance at practical completion followed by unit sales, or a stated primary exit followed by a fallback). A single exit-plan sentence or unordered alternatives are not enough.
Return `exit_sequence` as null when the evidence does not establish an order. Otherwise return `{ "version": "exit-sequence-v1", "steps": [...] }`. Each step must include stable `id`, contiguous integer `order` starting at 1, `kind` (`refinance|sale|disposal|repayment`), exact `subject_id` from the canonical facility IDs in CONTEXT or a phase ID you emit in this response, `predecessor_step_id` (null for step 1; preceding step ID thereafter), `trigger` (`date|event|condition` plus source wording), and `expected_timing` (`value` plus `basis`: contractual only for a stated contractual term/date, modelled only when a source model states it, or assumed only with an existing assumption record).
Every step requires `source_evidence` with exact `file_id` as the corpus filename, numeric `pdf_page` plus verbatim `quote`, OR both `sheet_name` and exact nonempty `cell_ids` plus quote for spreadsheets. Do not cite only a sheet name or only a page label. Emit `source_assertion_ids: []` and `assumption_refs: []`; the TypeScript bridge assigns assertion IDs after exact source matching. Never invent IDs, dates, ordering, or timing. If the sequence cannot be supported or anchored, return null.

## DETAILS
You MUST extract these fields (with value from the documents, NOT null unless truly absent):
- deal_type: "debt" or "equity" — classify by what the pack requests, never by whether a commitment exists: a funding application with no stated loan is still "debt"
- asset_class: the property type (residential, commercial, mixed, etc.)
- construction_costs: { amount, currency } — total construction/build costs
- total_development_cost: { amount, currency } — total development cost EXCLUDING finance costs (the ungeared basis: land + construction + fees + contingency + disposal/selling costs). Disposal fees (sales agent/legal on exit) ARE part of TDC even when the model's own subtotal excludes them — a line labelled "LTC (excl. Finance Costs)" can omit a separate DISPOSAL FEES section; cross-check TDC ≈ TOTAL COSTS − finance costs and prefer the model's TOTAL COSTS minus its FINANCE FEES section when they disagree.
- total_investment_cost: { amount, currency } — total investment / geared cost INCLUDING finance costs, fees and rolled-up interest. Do not assume TIC ≥ TDC without evidence that both amounts cover the same project perimeter, date, currency and that TIC explicitly includes all TDC components; if the document labels a figure "total geared costs" or "total costs including finance", it may belong here, subject to its stated scope
- community_infrastructure_levy: { amount, currency } — CIL liability if stated (e.g. "CIL £426,678"); never fold CIL into planning_status text
- sellable_area: { value: <number>, unit: "sqft" } — net sellable/saleable area (NSA) if the source states one; only when GIA/NIA are not stated
- gross_development_value: { amount, currency } — full-scheme GDV
- market_value: { amount, currency } — current market value (NOT GDV)
- purchase_price: { amount, currency }
- gross_internal_area: { value: <number>, unit: "sqft" } — GIA in sqft
- net_internal_area: { value: <number>, unit: "sqft" } — NIA in sqft
- residential_units: array of { property_type, bedrooms, quantity, floor_area: { value, unit }, expected_gdv: { amount, currency } } — expected_gdv is the PER-UNIT expected sale price/GDV when the documents state one (e.g. "expected average unit prices", a sales schedule, or per-type target prices); never multiply by quantity
- debt_structure: "whole_loan" | "senior_mezzanine" | "senior_only" | null
- interest_rate, loan_term, fees, guarantees, covenants — `fees` captures every stated lender fee INCLUDING the split: "2% fee, 50/50 on drawdown and exit" → { percentage: 2, split: "50/50 arrangement/exit" }. Never drop a stated fee % or split.
- use_of_funds, source_of_funds, exit_plan — the ASSET-LEVEL exit: how the investment ends (unit sales / disposal of the completed scheme / refinance into term debt). When the documents describe both a facility-repayment step (e.g. "bridge repaid by the development facility's first advance") and an asset-level exit (e.g. "sale of completed units"), report the asset-level exit — the facility step is a capital event, not the exit plan.
- finance_costs, purchaser_costs, project_gdv, day_1_value, stabilised_value — every other stated money/cost/value figure

## DEAL-TYPE FIELD EMPHASIS
{deal_type_guidance}

## KPIs
Every KPI is: { source, source_type, notes, scope, evidence_text, value }.

Extract these KPIs from the documents if explicitly stated:
- build_cost_per_area_unit: { amount, currency } — cost per sqft
- profit_on_cost: percentage — (GDV - TDC) / TDC * 100
- interest_coverage_ratio, debt_yield, net_initial_yield, gross_yield
- development_margin, sales_rate_per_sqft
- Any other KPI mentioned in the documents.

Set value to null for KPIs not stated or not computable from the documents."#;

/// Pass B sub-pass 2: the income side — tenancy schedule, rents, yields,
/// lease metrics and source assertions.
pub const PASS_B_INCOME: &str = r#"## INCOME SOURCE ASSERTIONS
Return candidate AtomicAssertion records for the stated income and market evidence. Use stable unique IDs prefixed with `income:`, status "candidate", source_type "extracted", and exact corpus filenames. One fact per assertion. Cite a verbatim quote and the one-based PDF page, or the exact worksheet and cell coordinates for spreadsheet evidence. Omit unanchored assertions.
- For a subject tenancy schedule, use subject_type "unit" and one consistent subject_candidate_key per scheduled demise across all its assertions. Emit unit_identifier, tenant_name, unit_passing_rent (annual money), unit_area, lease_start, lease_expiry and break_date only where their separate columns state them. Use the same explicit unit identifier in details. Keep grouped units on one agreement, preserve the aggregate rent and area once, and populate physical_unit_count only when the identifiers explicitly establish the number.
- A superior/head lease is title evidence and ground rent is an outgoing. Neither is an occupational lease. Keep vendor guarantees, rent top-ups, licence income and ancillary agreements separate. Preserve stated dates, duration, payer, trigger and any cap as evidence. A duration without a commencement date does not establish either calendar endpoint. Do not allocate a mixed rent and support amount where the split is unknown.
- Emit dated broker comparables with subject_type "asset" and one stable key prefixed with `comparable_` per transaction. Use comparable_date, comparable_consideration, comparable_yield, comparable_rent_psf and comparable_area as stated; preserve area basis, qualifying terms and the original date precision in the quote. Comparable attributes never populate the subject rent roll or market value.

## DETAILS
You MUST extract these fields (with value from the documents, NOT null unless truly absent):
- commercial_units: FULL tenancy schedule when the documents contain one — for each let unit: unit_identifier, tenant_name, unit_area: { value, unit }, unit_passing_rent: { amount, currency }, unit_passing_rent_per_area_unit, unit_erv, unit_lease_start, unit_lease_expiry, unit_break_date (YYYY-MM-DD), unit_break_penalty { amount, currency }, unit_break_notice_months, unit_extension_approach, unit_lease_notes (rent-free, exclusivity, other stated per-unit terms), lease_type (e.g. FRI, IRI), epc_rating, rent_review_mechanism, rent_review_frequency, rent_review_next_due. Populate EVERY field the schedule states — tenant, rent and lease dates are the point of the schedule. For unlet/development units emit the unit with the fields that exist only.
- unit_passing_rent must be a money object with a numeric amount and ISO currency. Preserve the original source literal in evidence. Keep annual rent separate from rent per sq ft.
- Each PDF schedule row should carry source_file_id (exact corpus filename), source_page (one-based page) and evidence_text (verbatim row text on that page). Use ISO dates for commencement, expiry, reviews and breaks; leave unknown dates null. Cite spreadsheet rows in the assertions.
- Keep dated passing rent, marketed rent including support, vendor quoted yield and any market rent or valuation scenario on their source bases. Do not create NOI from gross rent, take an indicative benchmark as contracted rent, or infer current occupancy from a historical schedule.
- A rent-review date and a break-option date are separate schedule columns. Do not copy a break date into the review field unless both columns expressly state it. The asset summary may use only the earliest expressly stated review date, with its unit attribution.
- tenants: flat array of every distinct tenant name
- key_tenant: { name, rent_percentage, credit_rating, track_record } — largest tenant by income share
- passing_rent_per_annum, passing_rent_per_area_unit, net_initial_yield, equivalent_yield, reversionary_yield, stabilised_yield, estimated_rental_value — stated asset-level income and yield figures
- wault_to_break, wault_to_expiry — weighted-average unexpired lease term, stated or schedule-derivable
- vacancy_rate, vacant_area, vacant_possession — stated vacancy metrics. Capture occupancy at the stated date and its basis (unit count, area, rooms or beds). Keep occupied, vacant, pre-let, under offer and unverified distinct. A vendor-guaranteed vacancy remains vacant. For hotel, PBSA and other operating assets, preserve reported operating metrics by period and distinguish operating revenue, budget and rental income.
- lease_length_remaining, tenure_length, rent_review_mechanism, rent_review_frequency, rent_review_next_due, tenant_credit_rating — asset-level lease/tenure facts
- net_operating_income, ground_rent_per_annum, operating_costs — stated income/cost figures
- Income totals are WHOLE-SCHEME: estimated_rental_value and net_operating_income cover every rental stream the schedule shows (residential + commercial + parking/ancillary). When the schedule states a count and a rate but no printed total, derive it (e.g. 208 spaces × £175/month × 12 = £436,800/yr) and note the derivation in notes. A stated opex % applies to the same whole-scheme gross.
- epc_rating, tenure
- year_built, last_refurbished — use a calendar year only when the source explicitly dates construction or completion. "Recently refurbished" or "just undergone refurbishment" does not establish a year; lease commencement dates are not works-completion dates. Retain the relative wording as evidence and leave the year null."#;

/// Pass B sub-pass 3: parties, narrative and descriptive fields.
/// Returns {"details": {...}} only.
pub const PASS_B_PARTIES: &str = r#"## DETAILS
You MUST extract these fields (with value from the documents, NOT null unless truly absent):
- ai_executive_summary: 2-3 sentence summary of the deal in plain English
- address: { line1, paon, property_name, street_name, city, postcode, country, region, saon, full_address }
- agent_details: { name, email, phone } — the selling/marketing agent or named contact in the pack's contact block (e.g. "Morgan Williams", contact footers). Always extract when stated.
- document_date: the pack/publication date the document states (e.g. "April 2024" particulars, a dated report, an "as at" date). Preserve the stated precision — month-year when no day is given.
- borrower_details: { name, type, track_record, email, phone, corporate_structure } — `corporate_structure` names the sponsor/parent GROUP behind a borrower SPV whenever the pack identifies one (structure chart, shareholder list, "X Ltd, a Strawberry Star company"). An SPV borrower alone leaves the sponsor invisible downstream — always populate it when a parent group is named. `name` is the LEGAL borrower only: when the pack evidences an entity in the ownership structure but never states it borrows, leave borrower_details.name null and note the candidate in notes — an ownership-chart entity is not the obligor.
- sponsor_principals: [{ name, role, company, shareholding_pct, shareholding_company, director_of, track_record: [{ name, description }] }] — extract EVERY named principal/director/shareholder of the SPONSOR / borrower group from developer CVs, bios and structure charts; include a per-person track_record entry for each stated project or role. A principal must belong to the sponsor/borrower entity — staff of the contractor, selling agent, broker or another third party named in the pack are NOT sponsor principals. `company` must be the sponsor's own group company (e.g. the entity named as sponsor/developer/parent of the borrower SPV), never the contractor's company. Where a shareholding is stated, record `shareholding_company` (the company the shares are held in — often the borrower SPV) and `shareholding_pct`; record each directorship in `director_of` (list of company names). A person can direct a group company while holding shares in the SPV — keep the two distinct.
- planning_status
- construction_timelines: { start_date, completion_date, duration_months }
- insurance_requirements, capex_plan — `capex_plan` captures every stated capital-expenditure budget or works line (e.g. "£1.5m capex programme") with its money amount; a stated capex figure is part of the cost basis, never drop it
- current_asset_description: description of the property in its current state
- building_specification: description of planned/completed works"#;

// ─── Per-deal-type emphasis blocks ───────────────────────────────────────────
// PASS_B is the details pass — its field emphasis should only carry guidance
// for the deal type in front of it. An always-on list of every archetype
// bloats the prompt and dilutes the signal; pass A's classification chooses
// which blocks apply.

use serde_json::Value;

const G_ACQ_INCOME: &str = "- Acquisition / bridge on an income-producing asset (retail park, office, PLR-style): asking_price, purchase_price, day_1_value, market_value, purchaser_costs (SDLT + agent + legal — money amount OR % of price), the FULL commercial_units tenancy schedule, passing_rent_per_annum, net_initial_yield, wault_to_break, wault_to_expiry, vacancy_rate, key_tenant, rent_review_next_due, loan_term, interest_rate, fees, exit_plan, lender_tenant_exposure.";
const G_DEVELOPMENT: &str = "- Development deal: project_gdv AND gross_development_value (full scheme), total_development_cost, total_investment_cost, construction_costs, residential_units with per-unit expected_gdv AND expected_rent_pcm, phases, construction_timelines, planning_status, profit stated figures.";
const G_EQUITY: &str = "- Equity deal: deal_type \"equity\", purchase_price, purchaser_costs, the equity raise amount, target IRR/return metrics stated to investors, and the underlying asset economics (rent, value, NIY) — equity docs still describe the asset.";
const G_REFI_BRIDGE: &str = "- Refinance / disposal bridge: market_value, day_1_value, stabilised_value, loan_term, interest_rate, fees, exit_plan, current_asset_description.";
const G_STRUCTURED: &str = "- Structured non-debt transactions (sale & leaseback, ground lease, income strip, forward funding / forward commitment, promotion agreement): DO NOT fabricate a loan — the pack describes an investor paying a capital sum or rent stream, not a lender advancing a facility. Emit the facilities that actually exist (often none). Extract deal_type, finance_structure, sale_price / strip_price, leaseback_rent_per_annum / strip_rent_per_annum, leaseback_term_years / strip_term_years, rent_review, buyback_option, reversion, forward_purchase_price, forward_commitment, promoter_share.";
const G_PLANNING: &str = "- Planning-gain / strategic land (option agreement, promotion agreement, hybrid): current market_value vs consented_value are distinct — do not merge them. Extract option_agreement, promotion_agreement, planning_budget, overage_clause, deferred_consideration.";
const G_ISLAMIC: &str = "- Islamic finance (diminishing musharaka, ijara): the financier's contribution is the facility (debt_facility, role senior_debt); the customer_contribution is equity. Extract finance_structure, customer_contribution.";
const G_RP: &str = "- Social housing / registered provider: the lending basis is euv_sh_value; open_market_value_vacant_possession is an information-only comparator — extract both separately.";
const G_SPECIALIST_RESI: &str = "- Specialist residential (HMO, MUFB, PBSA): extract rental_assessment (e.g. gross rent less 25% deduction) and nomination_agreement (operator, beds, coverage).";
const G_TRADING: &str = "- Trading assets (care home, hotel, nursery, pub): adjusted_ebitda is the sizing figure; market_value may carry an MV1/MV2/MV3 basis note.";
const G_WORKOUT: &str = "- Workouts / amendments (maturity extension, covenant breach, cure, stressed refi): the existing facility usually IS the answer — extract existing_debt, extension_request, covenant_status, amendment_fee, warrants as stated.";
const G_SECOND_CHARGE: &str = "- Second charge / additional debt: existing_debt stays in place; the ask is incremental. Note combined-LTV context in notes.";
const G_PORTFOLIO: &str = "- Portfolio / cross-collateralised: extract portfolio_assets with per-asset value and release price; market_value is the aggregate.";
const G_GENERIC: &str = "- Extract every stated valuation, cost, income and structure field in the pack — purchase/market values, GDV, costs, rents/yields, loan terms, structure terms — per the field list above.";

/// Build the `{deal_type_guidance}` block for PASS_B from pass A's
/// classification. Only blocks matching the deal's signals are included —
/// a bridge pack shouldn't see specialist-resi or Islamic-finance prose.
/// Falls back to the generic line when classification gives no signal.
pub fn deal_type_guidance(classification: &Value) -> String {
    let text = serde_json::to_string(classification)
        .unwrap_or_default()
        .to_lowercase();
    let cat = |key: &str| {
        classification
            .get(key)
            .and_then(|o| o.get("category"))
            .and_then(|c| c.as_str())
            .unwrap_or("")
    };
    let has = |re_terms: &[&str]| re_terms.iter().any(|t| text.contains(t));

    let capital = classification
        .get("capital_position")
        .and_then(Value::as_str)
        .unwrap_or("");
    let project = cat("project_type");
    let loan = cat("loan_type");
    let operating = cat("operating_model");

    let mut blocks: Vec<&'static str> = Vec::new();
    let mut push = |b: &'static str| {
        if !blocks.contains(&b) {
            blocks.push(b)
        }
    };

    // Keyword hits on the serialised classification (descriptions, signals)
    // catch the archetypes that have no enum category of their own.
    if has(&[
        "leaseback",
        "income strip",
        "income_strip",
        "forward fund",
        "forward_fund",
        "forward commitment",
        "promotion agreement",
        "ground rent",
    ]) {
        push(G_STRUCTURED);
    }
    if has(&[
        "option agreement",
        "promotion agreement",
        "planning gain",
        "hope value",
        "overage",
        "strategic land",
    ]) {
        push(G_PLANNING);
    }
    if has(&["musharaka", "ijara", "islamic", "sharia"]) {
        push(G_ISLAMIC);
    }
    if has(&["registered provider", "social housing", "euv", "euv-sh"]) {
        push(G_RP);
    }
    if has(&[
        "hmo",
        "mufb",
        "pbsa",
        "student accommodation",
        "student housing",
    ]) {
        push(G_SPECIALIST_RESI);
    }
    if has(&[
        "covenant breach",
        "maturity extension",
        "amendment",
        "workout",
        "receivership",
        "cure",
    ]) {
        push(G_WORKOUT);
    }
    if has(&["second charge", "second_charge", "additional debt"]) {
        push(G_SECOND_CHARGE);
    }
    if has(&["portfolio", "cross-collateral", "cross collateral"]) {
        push(G_PORTFOLIO);
    }

    // Category-driven matches.
    if capital == "equity" || has(&["equity raise", "subscribe", "share capital"]) {
        push(G_EQUITY);
    }
    if project == "development"
        || operating == "development"
        || loan == "development"
        || has(&["gdv", "construction", "build programme"])
    {
        push(G_DEVELOPMENT);
    }
    if loan == "bridge" || project == "refinance" || has(&["bridge", "refinanc", "disposal"]) {
        push(G_REFI_BRIDGE);
    }
    if loan == "investment_term" || operating == "income_property" || project == "acquisition" {
        push(G_ACQ_INCOME);
    }
    if operating == "trading"
        || has(&[
            "ebitda",
            "care home",
            "hotel",
            "nursery",
            "pub",
            "holiday park",
        ])
    {
        push(G_TRADING);
    }

    if blocks.is_empty() {
        blocks.push(G_GENERIC);
    }
    blocks.join("\n")
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeMap;

    /// Field names appearing in the `- name[, name…]` bullets of a pass-B
    /// section's `## DETAILS` block, keyed by the pass that owns them.
    /// (KPI and valuation bullets elsewhere in the const are not details.)
    fn bullet_fields(section: &str) -> Vec<String> {
        let mut out = Vec::new();
        let mut in_details = false;
        for line in section.lines() {
            let line = line.trim();
            if line.starts_with("## ") {
                in_details = line.contains("DETAILS");
                continue;
            }
            if !in_details {
                continue;
            }
            let Some(rest) = line.strip_prefix("- ") else {
                continue;
            };
            // Field names run up to the first ':' or ' —' description.
            let head = rest.split(':').next().unwrap_or(rest);
            let head = head.split(" — ").next().unwrap_or(head);
            for tok in head.split([',', '/']).map(str::trim) {
                if !tok.is_empty()
                    && tok
                        .chars()
                        .all(|c| c.is_ascii_lowercase() || c == '_' || c.is_ascii_digit())
                {
                    out.push(tok.to_string());
                }
            }
        }
        out
    }

    /// Every details field the old single-pass PASS_B listed, copied from the
    /// pre-split prompt. Each must land in exactly one of the three sub-passes.
    const OLD_PASS_B_FIELDS: &[&str] = &[
        "ai_executive_summary",
        "deal_type",
        "address",
        "asset_class",
        "construction_costs",
        "total_development_cost",
        "total_investment_cost",
        "community_infrastructure_levy",
        "sellable_area",
        "gross_development_value",
        "market_value",
        "purchase_price",
        "gross_internal_area",
        "net_internal_area",
        "residential_units",
        "commercial_units",
        "agent_details",
        "document_date",
        "tenants",
        "key_tenant",
        "passing_rent_per_annum",
        "passing_rent_per_area_unit",
        "net_initial_yield",
        "equivalent_yield",
        "reversionary_yield",
        "stabilised_yield",
        "estimated_rental_value",
        "wault_to_break",
        "wault_to_expiry",
        "vacancy_rate",
        "vacant_area",
        "vacant_possession",
        "lease_length_remaining",
        "tenure_length",
        "rent_review_mechanism",
        "rent_review_frequency",
        "rent_review_next_due",
        "tenant_credit_rating",
        "net_operating_income",
        "ground_rent_per_annum",
        "operating_costs",
        "year_built",
        "last_refurbished",
        "debt_structure",
        "interest_rate",
        "loan_term",
        "fees",
        "guarantees",
        "covenants",
        "use_of_funds",
        "source_of_funds",
        "exit_plan",
        "borrower_details",
        "sponsor_principals",
        "planning_status",
        "epc_rating",
        "tenure",
        "construction_timelines",
        "insurance_requirements",
        "capex_plan",
        "current_asset_description",
        "building_specification",
    ];

    #[test]
    fn pass_b_split_covers_every_old_field_exactly_once() {
        let mut seen: BTreeMap<String, usize> = BTreeMap::new();
        for section in [PASS_B_ECONOMICS, PASS_B_INCOME, PASS_B_PARTIES] {
            for f in bullet_fields(section) {
                *seen.entry(f).or_default() += 1;
            }
        }
        let dupes: Vec<&String> = seen
            .iter()
            .filter(|(_, n)| **n > 1)
            .map(|(f, _)| f)
            .collect();
        assert!(dupes.is_empty(), "fields in multiple passes: {dupes:?}");
        for field in OLD_PASS_B_FIELDS {
            assert!(
                seen.contains_key(*field),
                "{field} not covered by any pass-B sub-pass"
            );
        }
    }
}
