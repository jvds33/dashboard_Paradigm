import PageHeader from '../components/PageHeader.jsx';
import NarrativeBlock from '../components/NarrativeBlock.jsx';
import MethodologyCallout from '../components/MethodologyCallout.jsx';

export default function BlockPage({ page, meta, blockComponents }) {
  const blocks = (page.blocks || []).filter(
    (b) => b && b.n !== 0 && b.hidden !== true
  );

  return (
    <div className="flex min-h-0 flex-1 flex-col w-full">
      <PageHeader
        title={page.title}
        subtitle={page.subtitle || meta?.tenant_name}
      />

      {page.methodology && (
        <div className={`shrink-0 ${page.methodology_emphasis ? 'mb-4' : 'mb-3'}`}>
          <MethodologyCallout
            title={page.methodology_title}
            emphasis={!!page.methodology_emphasis}
          >
            {page.methodology}
          </MethodologyCallout>
        </div>
      )}

      <div
        className="flex-1 min-h-0 grid gap-4 items-stretch"
        style={{
          gridTemplateColumns:
            blocks.length >= 2 ? 'minmax(0,1fr) minmax(0,1fr)' : 'minmax(0,1fr)',
          gridTemplateRows: 'minmax(0, 1fr)',
        }}
      >
        {blocks.map((block, idx) => {
          const Comp = blockComponents[block.type];
          if (!Comp) return null;
          return (
            <div
              key={idx}
              className="bg-white border border-brand-line rounded-xl p-4 flex flex-col min-h-0 h-full"
            >
              {block.title && (
                <div className="mb-1.5 shrink-0">
                  <h2 className="text-sm font-semibold text-brand-ink leading-tight">{block.title}</h2>
                  {block.subtitle && (
                    <p className="text-[10px] text-brand-muted italic leading-snug mt-0.5">
                      {block.subtitle}
                    </p>
                  )}
                </div>
              )}
              <div className="flex-1 min-h-0">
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
