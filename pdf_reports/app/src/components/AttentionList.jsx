import { PARADIGMA } from '../theme.js';

/**
 * Opvolglijst — één regel per respondent met een lage score (attention_list).
 *
 * Doel is dat de lezer maandag kan bellen: wie het was, welk cijfer, en in hun
 * eigen woorden waarom.
 *
 * Layout: de score-pill hangt in een linkergoot, waardoor de organisatienaam en
 * alle antwoorden op één tekstkolom uitlijnen. Die uitlijning bakent de
 * respondent af, dus er is geen enkele lijn of kader nodig — groeperen gebeurt
 * met nabijheid. Binnen een respondent staat alles krap op elkaar (4 en 12px),
 * tussen respondenten ligt 24px. Dat verschil van zes keer maakt de blokken
 * leesbaar zonder één streep te trekken.
 *
 * `tone` onderscheidt detractors van passives; die zit in de pill, het enige
 * gekleurde element, zodat het cijfer het anker van de regel blijft.
 *
 * Props:
 *   rows: [{ org, score, aspect_mean, fields: [{label, text, truncated}] }]
 *   tone: 'negative' | 'neutral'
 */
const TONES = {
  negative: PARADIGMA.danger,
  neutral: PARADIGMA.accentBlue,
};

// Breedte van de linkergoot: pill (34px) plus 10px lucht.
const GUTTER = 44;

export default function AttentionList({ rows = [], tone = 'negative' }) {
  if (!rows.length) return null;
  const accent = TONES[tone] || TONES.negative;

  return (
    <div className="w-full min-w-0 columns-2 gap-x-8 [column-fill:_balance]">
      {/* Scheiding tússen respondenten wél, naast de antwoorden niet: die
          zijlijnen maakten van elke pagina gelinieerd papier. Eén neutrale
          haarlijn per respondent, met ruim wit erboven, houdt de kleur in de
          pill en de blokken duidelijk los. */}
      {rows.map((row, idx) => (
        <article
          key={idx}
          className="break-inside-avoid"
          style={{
            borderTop: `1px solid ${PARADIGMA.line}`,
            paddingTop: 11,
            marginBottom: 19,
          }}
        >
          <header className="flex items-center gap-2.5">
            <ScorePill score={row.score} accent={accent} />
            <h3 className="min-w-0 flex-1 text-[12.5px] font-bold leading-tight text-brand-ink">
              {row.org || 'Organisatie niet opgegeven'}
            </h3>
          </header>

          {/* Antwoorden lijnen uit onder de naam, niet onder de pill. */}
          <div style={{ marginLeft: GUTTER }}>
            {row.fields?.map((f, i) => (
              <div key={i} style={{ marginTop: i === 0 ? 9 : 13 }}>
                <div
                  className="text-[8px] uppercase tracking-[0.09em] font-semibold leading-none"
                  style={{ color: PARADIGMA.muted }}
                >
                  {f.label}
                </div>
                <p className="mt-1.5 text-[10px] leading-relaxed italic text-brand-ink">
                  {f.text}
                </p>
              </div>
            ))}
          </div>
        </article>
      ))}
    </div>
  );
}

function ScorePill({ score, accent }) {
  return (
    <span
      className="shrink-0 inline-flex flex-col items-center justify-center rounded-md text-white"
      style={{ backgroundColor: accent, width: 34, paddingTop: 3, paddingBottom: 4 }}
    >
      <span className="text-[6.5px] uppercase tracking-[0.12em] font-semibold leading-none opacity-80">
        NPS
      </span>
      <span className="text-[15px] font-extrabold tabular-nums leading-none mt-0.5">
        {score}
      </span>
    </span>
  );
}
