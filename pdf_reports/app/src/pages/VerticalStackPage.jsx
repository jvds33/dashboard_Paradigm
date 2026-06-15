import PageHeader from '../components/PageHeader.jsx';
import NarrativeBlock from '../components/NarrativeBlock.jsx';
import MethodologyCallout from '../components/MethodologyCallout.jsx';
import { LikertLegend } from '../components/StackedLikertBar.jsx';

/**
 * Vertical-stack page template — N blocks stacked top-to-bottom, each
 * full-width, each with a small title bar above. Used when blocks are
 * naturally wide (e.g. multiple stacked-likert sections that share the
 * same scale and don't need to live next to each other in a grid).
 */
export default function VerticalStackPage({ page, meta, blockComponents }) {
  const blocks = (page.blocks || []).filter(
    (b) => b && b.n !== 0 && b.hidden !== true
  );

  const likertBlocks = blocks.filter((b) => b.type === 'stacked_likert');
  const sharedLikertScale =
    likertBlocks.length > 1 ? likertBlocks[0].scale || [1, 5] : null;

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

      <div className="flex-1 min-h-0 flex flex-col gap-3">
        {blocks.map((block, idx) => {
          const Comp = blockComponents[block.type];
          if (!Comp) return null;
          return (
            <div
              key={idx}
              className="bg-white border border-brand-line rounded-xl px-4 py-3 flex flex-col min-h-0 flex-1"
            >
              {block.title && (
                <div className="mb-2 shrink-0">
                  <h2 className="text-[11px] uppercase tracking-wide font-semibold text-brand-secondary leading-tight">
                    {block.title}
                  </h2>
                  {block.subtitle && (
                    <p className="text-[9.5px] text-brand-muted italic leading-snug mt-0.5">
                      {block.subtitle}
                    </p>
                  )}
                </div>
              )}
              <div className="flex-1 min-h-0">
                <Comp
                  {...block}
                  {...(sharedLikertScale && block.type === 'stacked_likert'
                    ? { hideLegend: true }
                    : {})}
                />
              </div>
            </div>
          );
        })}
      </div>

      {sharedLikertScale && (
        <div className="mt-2 shrink-0">
          <LikertLegend scale={sharedLikertScale} />
        </div>
      )}

      <NarrativeBlock narrative={page.narrative} />
    </div>
  );
}
