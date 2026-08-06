function toggleTheme(){
  const html=document.documentElement;
  const isDark=html.getAttribute('data-theme')==='dark';
  html.setAttribute('data-theme',isDark?'light':'dark');
  document.getElementById('themeIcon').textContent=isDark?'☾':'☀';
  document.getElementById('themeLabel').textContent=isDark?'Dark':'Light';
  if(ctx){ctx.strokeStyle=isDark?'#3a6bad':'#1a3a6e';}
}
