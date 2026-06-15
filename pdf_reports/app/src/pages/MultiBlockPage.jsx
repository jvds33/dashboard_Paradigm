import PageHeader from '../components/PageHeader.jsx';
import NarrativeBlock from '../components/NarrativeBlock.jsx';
import MethodologyCallout from '../components/MethodologyCallout.jsx';

function gridTemplateFor(count) {
  switch (count) {
    case 1:
      return { cols: 'minmax(0,1fr)', rows: 'minmax(0,1fr)' };
    case 2:
      return { cols: 'minmax(0,1fr) minmax(0,1fr)', rows: 'minmax(0,1fr)' };
    case 3:
      return {
        // Smaller first column (e.g. categorical), wider second (e.g. likert bars)
        cols: 'minmax(0, 5fr) minmax(0, 8fr)',
        // Shorter top row (two cards), more height for full-width block below
        rows: 'minmax(0, 5fr) minmax(0, 8fr)',
        areas: '"a b" "c c"',
      };
    case 4:
    default:
      return {
        cols: 'minmax(0,1fr) minmax(0,1fr)',
        rows: 'minmax(0,1fr) minmax(0,1fr)',
      };
  }
}

export default function MultiBlockPage({ page, meta, blockComponents }) {
  const rawBlocks = page.blocks || [];
  const blocks = rawBlocks.filter((b) => b && b.n !== 0 && b.hidden !== true);

  const tpl = gridTemplateFor(blocks.length);
  const areaLetters = ['a', 'b', 'c', 'd'];

  return (
    <div className="flex flex-col h-full w-full">
      <PageHeader
        title={page.title}
        subtitle={page.subtitle || meta?.tenant_name}
      />

      {page.methodology && (
        <div className="mb-3 shrink-0">
          <MethodologyCallout title={page.methodology_title}>
            {page.methodology}
          </MethodologyCallout>
        </div>
      )}

      <div
        className="flex-1 min-h-0 grid gap-4"
        style={{
          gridTemplateColumns: tpl.cols,
          gridTemplateRows: tpl.rows,
          gridTemplateAreas: tpl.areas,
        }}
      >
        {blocks.map((block, idx) => {
          const Comp = blockComponents[block.type];
          if (!Comp) return null;
          const style = tpl.areas ? { gridArea: areaLetters[idx] } : undefined;
          return (
            <div
              key={idx}
              className="bg-white border border-brand-line rounded-xl p-4 flex flex-col min-h-0 min-w-0"
              style={style}
            >
              {block.title && (
                <div className="mb-2 shrink-0">
                  <h2 className="text-xs uppercase tracking-wide font-semibold text-brand-muted leading-tight">
                    {block.title}
                  </h2>
                  {block.subtitle && (
                    <p className="text-[9.5px] text-brand-muted italic leading-snug mt-0.5">
                      {block.subtitle}
                    </p>
                  )}
                </div>
              )}
              <div className="flex-1 min-h-0 min-w-0">
                <Comp {...block} />
              </div>
            </div>
          );
        })}
      </div>

      <NarrativeBlock narrative={page.narrative} />
    </div>
  );
}
