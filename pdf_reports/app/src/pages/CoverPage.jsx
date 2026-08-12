import { PARADIGMA_LOGO, PARADIGMA_TAGLINE, PARADIGMA_COMPANY } from '../theme.js';

export default function CoverPage({ page, meta }) {
  return (
    <div className="relative flex flex-col h-full w-full">
      {/* Accent band left */}
      <div
        className="absolute left-0 top-0 bottom-0 w-2 rounded-l-2xl"
        style={{ background: 'linear-gradient(180deg, #7FB5A3 0%, #9FC5E8 100%)' }}
      />

      <div className="flex-1 flex flex-col justify-between pl-8 pr-4 py-6">
        {/* Top: logo + company */}
        <div className="flex items-center justify-between">
          <img src={PARADIGMA_LOGO} alt="Paradigma Groep" className="h-12 w-auto" />
          <div className="text-right">
            <div className="text-[10px] uppercase tracking-[0.2em] text-brand-muted font-semibold">
              {meta?.label_name || 'Immediator'}
            </div>
            <div className="text-[10px] text-brand-muted mt-0.5">Rapportage</div>
          </div>
        </div>

        {/* Middle: title block */}
        <div className="max-w-3xl">
          <div className="h-1 w-14 bg-brand-accent mb-5 rounded-full" />
          <h1 className="text-[44px] font-bold text-brand-primary leading-[1.05] tracking-tight">
            {page.title}
          </h1>
          {page.subtitle && (
            <p className="text-lg text-brand-secondary mt-4 leading-snug">{page.subtitle}</p>
          )}
          <p className="text-[11px] italic text-brand-muted mt-6 tracking-wide">
            {PARADIGMA_TAGLINE}
          </p>
        </div>

        {/* Bottom: metadata grid */}
        <div className="grid grid-cols-4 gap-8 border-t border-brand-line pt-5">
          <div>
            <div className="text-[9px] uppercase text-brand-muted tracking-widest font-semibold">
              Label
            </div>
            <div className="text-sm font-semibold text-brand-primary mt-1.5">
              {meta?.label_name || meta?.tenant_name || '—'}
            </div>
          </div>
          <div>
            <div className="text-[9px] uppercase text-brand-muted tracking-widest font-semibold">
              Onderdeel
            </div>
            <div className="text-sm font-semibold text-brand-primary mt-1.5">
              {PARADIGMA_COMPANY}
            </div>
          </div>
          <div>
            <div className="text-[9px] uppercase text-brand-muted tracking-widest font-semibold">
              Datum meting
            </div>
            <div className="text-sm font-semibold text-brand-primary mt-1.5">
              {meta?.wave_date || '—'}
            </div>
          </div>
          <div>
            {/* `respondent_count` is de set ná alle filters, dus niet iedereen
                die de vragenlijst opende. Zonder "in analyse" spreekt dit getal
                het deelnemersaantal op de Algemeen-pagina tegen. */}
            <div className="text-[9px] uppercase text-brand-muted tracking-widest font-semibold">
              Respondenten in analyse
            </div>
            <div className="text-sm font-semibold text-brand-primary mt-1.5">
              {meta?.respondent_count ?? '—'}
            </div>
          </div>
        </div>
      </div>
    </div>
  );
}
