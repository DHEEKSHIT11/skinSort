/* Carries a photo the patient already checked on /patients over to /submit.
 *
 * The photo stays in this browser (IndexedDB): nothing is uploaded until the patient presses
 * "Send to a dermatologist" on /submit, which takes the photo out of storage as soon as it loads.
 */
var PhotoHandoff = (function () {
  var DB = "skinsort", STORE = "handoff", KEY = "photo";

  function run(mode, action) {
    return new Promise(function (resolve, reject) {
      if (!window.indexedDB) { reject(new Error("IndexedDB is not available")); return; }
      var open = indexedDB.open(DB, 1);
      open.onupgradeneeded = function () { open.result.createObjectStore(STORE); };
      open.onerror = function () { reject(open.error); };
      open.onsuccess = function () {
        var db = open.result;
        var tx = db.transaction(STORE, mode);
        var request = action(tx.objectStore(STORE));
        tx.oncomplete = function () { db.close(); resolve(request.result); };
        tx.onerror = tx.onabort = function () { db.close(); reject(tx.error); };
      };
    });
  }

  return {
    save: function (file) { return run("readwrite", function (s) { return s.put(file, KEY); }); },
    // read and delete in one go, so a photo is never left behind in the browser
    take: function () {
      return run("readwrite", function (s) { var request = s.get(KEY); s.delete(KEY); return request; });
    }
  };
})();
