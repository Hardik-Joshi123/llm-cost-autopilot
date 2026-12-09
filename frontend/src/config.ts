export const publicDemo = import.meta.env.VITE_PUBLIC_DEMO === 'true';
export const requireWorkspace = !publicDemo && import.meta.env.VITE_REQUIRE_WORKSPACE === 'true';
