import PageHeader from '../components/PageHeader.jsx';
import NarrativeBlock from '../components/NarrativeBlock.jsx';
import PriorityPlot from '../components/PriorityPlot.jsx';
import DriverCard from '../components/DriverCard.jsx';
import { PARADIGMA } from '../theme.js';

/**
 * "Drivers NPS" page — shows the priority plot with the six most-mentioned
 * NPS drivers extracted from open answers, plus a card per driver.
 *
 * Expects exactly one block of type "nps_drivers" in page.blocks with shape:
 *   {
 *     type: "nps_drivers",
 *     n: <int>,                       // # respondents whose answers were classified
 *     plot: { x_domain, y_domain }?,  // optional axis domains
 *     drivers: [{ rank, sign, subtheme, description, impact, mentions_pct, mentions_n }, ...]
 *   }
 */
export default function NPSDriversPage({ page, meta }) {
  const block = (page.blocks || []).find((b) => b.type === 'nps_drivers');
  const drivers = block?.drivers || [];
  const n = block?.n ?? 0;
  const xDomain = block?.plot?.x_domain;
  const yDomain = block?.plot?.y_domain;

  return (
    <div className="flex h-full min-h-0 flex-col">
      <PageHeader
        title={page.title}
        subtitle={page.subtitle || meta?.tenant_name}
      />

      {/* Top row: priority plot + methodology */}
      <div
        className="grid gap-4 shrink-0 mb-3"
        style={{
          gridTemplateColumns: 'minmax(0, 6fr) minmax(0, 5fr)',
          height: 300,
        }}
      >
        <div className="bg-white border border-brand-line rounded-xl p-3 flex flex-col min-h-0 overflow-hidden">
          <PriorityPlot
            drivers={drivers}
            xDomain={xDomain}
            yDomain={yDomain}
          />
        </div>
        <DriversInfoCallout n={n} />
      </div>

      {/* Bottom: 3×2 driver cards */}
      <div
        className="flex-1 min-h-0 grid gap-3"
        style={{
          gridTemplateColumns: 'repeat(3, minmax(0, 1fr))',
          gridTemplateRows: 'repeat(2, minmax(0, 1fr))',
        }}
      >
        {drivers.length === 0 ? (
          <div
            className="col-span-3 row-span-2 flex items-center justify-center text-[12px] italic"
            style={{ color: PARADIGMA.muted }}
          >
            Geen drivers beschikbaar.
          </div>
        ) : (
          drivers.map((d) => <DriverCard key={d.rank} {...d} />)
        )}
      </div>

      <NarrativeBlock narrative={page.narrative} />
    </div>
  );
}

function DriversInfoCallout({ n }) {
  return (
    <div
      className="rounded-xl border px-5 py-4 flex flex-col gap-3 overflow-hidden"
      style={{
        background: 'rgba(159, 197, 232, 0.12)',
        borderColor: PARADIGMA.accentBlue,
      }}
    >
      <div className="flex items-start gap-3">
        <div
          aria-hidden
          className="shrink-0 mt-0.5 flex items-center justify-center rounded-full"
          style={{
            width: 22,
            height: 22,
            background: PARADIGMA.secondary,
            color: '#FFFFFF',
            fontSize: 12,
            fontWeight: 700,
            fontFamily: 'serif',
          }}
        >
          i
        </div>
        <div className="min-w-0">
          <h3
            className="text-[13px] font-semibold leading-tight"
            style={{ color: PARADIGMA.primary }}
          >
            Van open antwoord naar concrete driver.
          </h3>
          <p
            className="mt-1.5 text-[10.5px] leading-snug"
            style={{ color: PARADIGMA.primary }}
          >
            Alle open antwoorden bij de NPS-vraag zijn verzameld en
            geanalyseerd. Hieruit komen hoofd- en subthema's naar voren;
            elk antwoord wordt aan het bijbehorende thema gekoppeld. De
            belangrijkste zes zijn in de plot geplot als{' '}
            <span className="font-semibold">drivers van NPS</span>.
          </p>
        </div>
      </div>

      <div>
        <div
          className="text-[9px] uppercase tracking-widest font-bold mb-1"
          style={{ color: PARADIGMA.muted }}
        >
          In de plot
        </div>
        <ul
          className="text-[10.5px] leading-snug space-y-0.5 pl-3"
          style={{ color: PARADIGMA.primary }}
        >
          <li>
            <span className="font-semibold">X-as: Impact op NPS</span>, hoe
            sterk een driver de NPS op- of neertrekt.
          </li>
          <li>
            <span className="font-semibold">Y-as: Vermeldingen</span>, hoe
            vaak klanten het thema noemen (%).
          </li>
          <li>
            <span
              className="inline-block w-2 h-2 rounded-full mr-1 align-middle"
              style={{ background: PARADIGMA.accent }}
            />
            <span className="font-semibold">Groen</span> = positieve impact,{' '}
            <span
              className="inline-block w-2 h-2 rounded-full mx-1 align-middle"
              style={{ background: PARADIGMA.danger }}
            />
            <span className="font-semibold">rood</span> = negatieve impact.
          </li>
        </ul>
      </div>

      <div>
        <div
          className="text-[9px] uppercase tracking-widest font-bold mb-1"
          style={{ color: PARADIGMA.muted }}
        >
          In de kaarten
        </div>
        <p
          className="text-[10.5px] leading-snug"
          style={{ color: PARADIGMA.primary }}
        >
          De zes drivers staan hieronder op volgorde van prioriteit. Per
          kaart zie je een korte samenvatting, de{' '}
          <span className="font-semibold">impact op NPS</span> en het{' '}
          <span className="font-semibold">aantal vermeldingen</span>.{' '}
          <span style={{ color: PARADIGMA.accent, fontWeight: 600 }}>
            Groene kaarten
          </span>{' '}
          = positieve drivers,{' '}
          <span style={{ color: PARADIGMA.danger, fontWeight: 600 }}>
            rode kaarten
          </span>{' '}
          = aandachtspunten. Op basis van{' '}
          <span className="font-semibold">{n}</span> open antwoorden.
        </p>
      </div>
    </div>
  );
}
