export default function PageHeader({ title, subtitle, periodLine }) {
  return (
    <div className="pb-3 mb-4 shrink-0 relative">
      <div className="absolute left-0 bottom-0 h-[3px] w-16 bg-brand-accent rounded-full" />
      <div className="absolute left-16 bottom-0 h-[3px] right-0 bg-brand-line rounded-full" />
      <h1 className="text-[22px] font-bold text-brand-primary leading-tight tracking-tight">
        {title}
      </h1>
      {subtitle && (
        <p className="text-[11px] text-brand-muted mt-1 leading-snug">{subtitle}</p>
      )}
      {periodLine && (
        <p className="text-[10px] text-brand-muted mt-0.5 uppercase tracking-wider">
          {periodLine}
        </p>
      )}
    </div>
  );
}
