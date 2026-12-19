// Fonctions injectées dans la page Shiny de Regard 360 par src/shiny_regard360.py.
// Elles pilotent les menus (selectize) et lisent le tableau (DataTables).
(() => {
  if (window.__r360) return true;
  const attendre = (ms) => new Promise((r) => setTimeout(r, ms));
  let nbIdle = 0;
  let occupe = false;
  $(document).on("shiny:idle", () => { nbIdle += 1; occupe = false; });
  $(document).on("shiny:busy", () => { occupe = true; });
  const sz = (id) => $("#" + id)[0].selectize;

  // Attend que le serveur ait fini de réagir : au moins un nouvel « idle »,
  // puis 500 ms sans nouvelle activité (les mises à jour s'enchaînent :
  // thème -> liste d'indicateurs -> années…).
  async function attendreCalme(avant, delaiMs) {
    const debut = Date.now();
    while (Date.now() - debut < delaiMs) {
      if (nbIdle > avant && !occupe) {
        const n = nbIdle;
        await attendre(500);
        if (n === nbIdle && !occupe) return true;
      }
      await attendre(100);
    }
    return false;
  }

  window.__r360 = {
    connecte: () => !!(window.Shiny && Shiny.shinyapp && Shiny.shinyapp.isConnected()),
    options: (id) => Object.keys(sz(id).options),
    valeur: (id) => sz(id).getValue(),
    async choisir(id, valeur, delaiMs) {
      const s = sz(id);
      if (s.getValue() === valeur) return true;
      if (!(valeur in s.options)) throw new Error("Option inconnue pour " + id + " : " + valeur);
      const avant = nbIdle;
      s.setValue(valeur);
      return attendreCalme(avant, delaiMs || 30000);
    },
    async tableau(delaiMs) {
      const dt = $("#table_ra table.dataTable").DataTable();
      await new Promise((res) => {
        const minuterie = setTimeout(res, delaiMs || 15000);
        dt.one("draw", () => { clearTimeout(minuterie); res(); });
        dt.page.len(-1).draw();
      });
      return {
        entetes: dt.columns().header().toArray().map((h) => h.innerText.trim()),
        lignes: dt.rows().data().toArray(),
      };
    },
    definition: () => ((document.getElementById("definition") || {}).innerText || "").trim(),
  };
  return true;
})()
