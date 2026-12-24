export function SkeletonCard({ rows = 3 }: { rows?: number }) {
  return (
    <div className="bg-white border border-slate-200 rounded-md p-4 space-y-2.5 animate-pulse">
      <div className="h-3 w-28 bg-slate-200 rounded" />
      {Array.from({ length: rows }).map((_, i) => (
        <div key={i} className="h-4 bg-slate-100 rounded w-full" />
      ))}
    </div>
  );
}

export function SkeletonKpiRow({ count = 7 }: { count?: number }) {
  return (
    <div className="grid grid-cols-2 md:grid-cols-4 xl:grid-cols-7 gap-3">
      {Array.from({ length: count }).map((_, i) => (
        <div
          key={i}
          className="bg-white border border-slate-200 rounded-md p-3.5 space-y-2 animate-pulse"
        >
          <div className="h-2.5 w-20 bg-slate-200 rounded" />
          <div className="h-6 w-14 bg-slate-200 rounded" />
          <div className="h-2.5 w-24 bg-slate-100 rounded" />
        </div>
      ))}
    </div>
  );
}
