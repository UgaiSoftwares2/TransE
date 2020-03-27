<template>
  <div id="app">
  <b-form-select v-model="selected" :options="options"></b-form-select>
  <b-form-input v-model="text" placeholder="Enter your name"></b-form-input>
  <b-button type="button" class="btn btn-primary mb-2" @click="OnClick($event)">Search</b-button>
  <b-card title="Card Title" no-body>
    <b-card-header header-tag="nav">
    <b-nav card-header pills fill>
    <b-nav-item id="aboutId" v-bind:to='"/about/" + selected' exact exact-active-class="active">Profile</b-nav-item>
    <b-nav-item v-bind:to='"/prediction/" + selected' exact exact-active-class="active">Prediction</b-nav-item>
    <b-nav-item v-bind:to='"/hello/" + selected' exact exact-active-class="active">Cluster</b-nav-item>
    </b-nav>
   </b-card-header>
   <b-card-body id="cardBody0">
     <router-view></router-view>
   </b-card-body>
  </b-card>
  </div>
</template>

<script lang="ts">
// import { Component, Vue } from 'vue-property-decorator';
import axios from 'axios'
import { Vue, Emit, Prop } from 'vue-property-decorator'
import About from './components/About.vue'
import router from './router'
export default class App extends Vue {
   public msg: string = "Hello" ;

   public text: string = 'ABCDE';

   public map0 : { [key:string]: string; } = {"foo":"bar","afo":'"Maped data"' } ;
   public abc(a: string) : string {
          this.msg = "replaced msg" ;
          return "a" + a ;
   } ;

   public items: string[] = ['afo', 'bfo', 'cfo' ];

   public selected : string = 'AB-04000014' ;
   public options = [
	     { value: 'AB-04000014', text: 'AB-04000014' },
	     { value: 'AB-04007244', text: 'AB-04007244' },
	     { value: 'AB-04019433', text: 'AB-04019433' },
	     { value: 'AB-04008617', text: 'AB-04008617' },
	     { value: 'AB-04021334', text: 'AB-04021334' }
	] ;

   public OnClick(event: Event) {
       console.log(event.target) ;
       this.msg = "Clicked" ;
       router.push("/prediction/" + this.selected);
       router.replace("/about/" + this.selected);
       console.log(this.text) ;
       console.log(this.selected) ;
       console.log("Clicked") ;
   }

   // computed
   get ppp() : string {
        console.log("ppp is Called");
	return this.text ;
   } ;

   created() {
	console.log("HHHH");
   } 

}
</script>
