export default function NarrativeBlock({ narrative }) {
  const text = narrative?.override ?? narrative?.ai ?? '';
  if (!text) return null;
  return (
    <div className="mt-4 border-l-4 border-brand-accent bg-brand-bg rounded-r-lg px-4 py-3">
      <p className="text-[12px] leading-relaxed text-brand-primary whitespace-pre-line">
        {text}
      </p>
    </div>
  );
}
